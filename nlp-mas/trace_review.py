"""Validate claims about a calculator execution independently of the model's vote."""
from decimal import Decimal
from fractions import Fraction
import re

from experiment import output_text


def decimal_places(text):
    """Count displayed fractional digits, including any trailing zeroes."""
    text = text.strip()
    if re.fullmatch(r'[+-]?\d+(?:\.\d+)?', text):
        return len(text.partition('.')[2])
    return None


def comparison_view(failure, is_acceptance):
    """Show the same strings used by the relevant grader. Preserve the raw grade separately."""
    expected, expected_exit = failure['expected']
    observed, actual_exit = failure['observed']
    if is_acceptance:
        expected, observed = output_text(expected), output_text(observed)
    else:
        observed = observed.replace('\r\n', '\n')
    mismatch = next((i for i, (a,b) in enumerate(zip(expected, observed)) if a != b), None)
    if mismatch is None and len(expected) != len(observed):
        mismatch = min(len(expected), len(observed))
    return {**failure, 'expected':[expected,expected_exit], 'observed':[observed,actual_exit],
            'comparison':{'ignores_one_final_line_ending':is_acceptance, 'first_different_index':mismatch,
                          'expected_length':len(expected),'observed_length':len(observed),
                          'expected_decimal_places':decimal_places(expected),
                          'observed_decimal_places':decimal_places(observed)}}


def ignored_difference(diagnosis, comparison):
    """Require an explanation of a graded difference when final line endings do not count."""
    if not comparison.get('comparison',{}).get('ignores_one_final_line_ending'):
        return None
    texts = comparison['expected'][0], comparison['observed'][0]
    if any('\n' in t or '\r' in t for t in texts):
        return None
    if re.search(r'\b(?:new[ -]?line|line[ -]?(?:ending|break|terminator)|CRLF)\b|\\[nr]',
                 diagnosis.get('cause',''), re.IGNORECASE):
        return ('One final line ending is ignored. Explain the difference in the compared values '
                'without relying on an ungraded line ending.')
    return None


def conflicting_output(diagnosis, comparison):
    """Check explicit claims about numeric outputs, without matching counts or source line numbers."""
    claims = re.finditer(
        r"\b(expected|observed|actual)\s+(?:output|result|value|integer|string|stdout)"
        r"(?:\s+(?:is|was|of|to be))?\s*[:=]?\s*[\x60'\"]?([+-]?\d+(?:\.\d+)?)"
        r"(?![\w/]|\.\d|\.\.|\s+(?:digits?|places?|decimal|significant))",
        diagnosis.get('cause',''), re.IGNORECASE)
    for claim in claims:
        label = 'expected' if claim[1].lower() == 'expected' else 'observed'
        recorded = comparison[label][0].strip()
        if re.fullmatch(r'[+-]?\d+(?:\.\d+)?',recorded) and Decimal(claim[2]) != Decimal(recorded):
            return f"The claimed {label} value {claim[2]} differs from the graded {label} output {recorded!r}."
    return conflicting_display(diagnosis.get('cause',''), comparison)


def conflicting_display(claims, comparison):
    """Check explicit display claims. Source precision or significant digits alone are ambiguous."""
    details = comparison.get('comparison',{})
    for match in re.finditer(r'\b(?:mismatch|first difference) (?:at|starts at) (?:index|offset) (\d+)\b',
                             claims, re.I):
        position = details.get('first_different_index')
        if position is not None and str(position) != match[1]:
            return f'The first different character has zero-based index {position}, not {match[1]}.'
    unit = r'(?:decimal[ -]places?|fractional digits?|digits? after the decimal(?: point)?)'
    explicit = (r'\b(expected|observed|actual)(?:\s+(?:output|result|string|value))?'
                r'(?:\s+(?:has|contains|shows|uses|requires|of|is|was|with))?\s+(\d+)[ -]+' + unit + r'\b')
    for match in re.finditer(explicit, claims, re.I):
        label = 'expected' if match[1].lower()=='expected' else 'observed'
        places = decimal_places(comparison[label][0])
        if places is not None and str(places) != match[2]:
            return f'The {label} output shows {places} decimal places. The diagnosis claims {match[2]}.'
    # A shared unit in "N decimal places instead of the expected M" applies to both counts.
    paired = (r'\b(\d+)[ -]+' + unit + r'\s*,?\s*(?:instead of|rather than|versus|vs\.?)\s+'
              r'(?:the\s+)?(?:expected|required)\s+(\d+)(?!\w|\.\d)(?!\s+(?:significant|characters))')
    for match in re.finditer(paired,claims,re.I):
        places = decimal_places(comparison['expected'][0])
        if places is not None and str(places) != match[2]:
            return f'The expected output shows {places} decimal places. The diagnosis claims {match[2]}.'
    return None


def numeric_return(event):
    """Accept only a complete scalar recorded by the tracer, never evaluate trace text."""
    if event['event'] != 'return':
        return None
    value = event['detail'].partition(';')[0].removeprefix('return ')
    fraction = re.fullmatch(r'Fraction\((-?\d+), (\d+)\)', value)
    if fraction and int(fraction[2]):
        return Fraction(int(fraction[1]), int(fraction[2]))
    decimal = re.fullmatch(r"Decimal\('(-?\d+(?:\.\d+)?)'\)", value)
    if decimal:
        return Fraction(decimal[1])
    if re.fullmatch(r'-?\d+(?:\.\d+)?', value):
        return Fraction(value)
    return None


def agrees_with_display(value, text):
    """Compare the value at the precision actually shown; integer results must be exact."""
    decimal = Decimal(text)
    places = decimal.as_tuple().exponent
    tolerance = Fraction(1, 2 * 10**(-places)) if places < 0 else 0
    return abs(value - Fraction(decimal)) <= tolerance


def divergent_assignment(events, expected, observed):
    """Identify a value that already diverged before the statement that consumes it."""
    for assignment, use in zip(events,events[1:]):
        if (assignment['event']!='line' or use['event']!='line'
                or (assignment['file'],assignment['function'])!=(use['file'],use['function'])):
            continue
        target = re.match(r'(\w+)\s*=(?!=)',assignment.get('source',''))
        if not target or not re.search(r'\b'+target[1]+r'\b',use.get('source','')):
            continue
        number = r"[+-]?\d+(?:\.\d+)?"
        local = re.search(r'(?:^|, )'+target[1]+rf"=(Decimal\('{number}'\)|'{number}'|{number})(?=, |$)",
                          use['detail'])
        if not local:
            continue
        if local[1].startswith("'"):
            diverged = local[1][1:-1] == observed and observed != expected
        else:
            value = numeric_return({'event':'return','detail':'return '+local[1]})
            diverged = value == Fraction(observed) and not agrees_with_display(value,expected)
        if diverged:
            return {'divergent_assignment':str(assignment['sequence']), 'use_event':str(use['sequence']),
                    'value_before_use':local[0].removeprefix(', ')}
    return {}


def boundary_evidence(failure, trace):
    """Find a numeric function return carried into the caller and visible at output."""
    expected, expected_code = failure['expected']
    observed, observed_code = failure['observed']
    expected, observed = expected.strip(), observed.strip()
    if expected_code or observed_code or expected == observed:
        return None
    if not all(re.fullmatch(r'[+-]?\d+(?:\.\d+)?', item) for item in (expected, observed)):
        return None
    locations = trace['locations']
    for index in range(len(locations)-2, -1, -1):
        event = locations[index]
        value = numeric_return(event)
        if value is None:
            continue
        caller = locations[index+1]
        if (event['file'], event['function']) == (caller['file'], caller['function']):
            continue
        literal = event['detail'].partition(';')[0].removeprefix('return ')
        # Avoid confusing an inner operand with the value flowing to the output.
        if not re.search(r'\b\w+=' + re.escape(literal) + r'(?=, |$)', caller['detail']):
            continue
        if not agrees_with_display(value, observed):
            return None
        correct = agrees_with_display(value, expected)
        later = divergent_assignment(locations[index+1:],expected,observed) if correct else {}
        return {'return_event':str(event['sequence']), 'observed_return':literal,
                'caller':caller['function'], 'caller_event':str(caller['sequence']),
                'matches_observed_at_displayed_precision':True,
                'matches_expected_at_displayed_precision':correct, **later}
    return None


def event_order(event_id, boundary):
    """Record the actual position of an event without relying on a model to transcribe IDs."""
    if not boundary:
        return {}
    witness = boundary['return_event']
    return {'witness':witness, 'stage':'after_return' if int(event_id) > int(witness) else 'before_or_at_return'}


def remaining_events(trace, boundary):
    """After a veto, keep every executed location that the same rule would allow."""
    return [str(row['sequence']) for row in trace['locations']
            if contradiction({'causal_event':str(row['sequence']), **event_order(row['sequence'],boundary)},
                             trace,boundary) is None]


def contradiction(diagnosis, trace, boundary):
    """A reviewer cannot approve a diagnosis inconsistent with concrete trace facts."""
    events = {str(e['sequence']):e for e in trace['locations']}
    event = events.get(diagnosis['causal_event'])
    if not event:
        return 'The cited event was not executed.'
    if not boundary:
        return None
    matches = boundary['matches_expected_at_displayed_precision']
    after = int(event['sequence']) > int(boundary['return_event'])
    scope = diagnosis.get('stage')
    if matches and (not after or scope != 'after_return'):
        return (f"Event {boundary['return_event']} returned {boundary['observed_return']}, consistent with "
                "the expected display. The cited cause must explain the later output divergence.")
    if not matches and (after or scope != 'before_or_at_return'):
        return (f"Event {boundary['return_event']} already returned {boundary['observed_return']}, inconsistent "
                "with the expected value. The observed output reflects that return.")
    if 'divergent_assignment' in boundary and int(event['sequence']) >= int(boundary['use_event']):
        return (f"Before event {boundary['use_event']} the trace already records {boundary['value_before_use']}. "
                "The discrepancy was present before the cited statement ran.")
    if diagnosis.get('witness') != boundary['return_event']:
        return 'The diagnostic witness must cite the recorded return carried into the output path.'
    return None
