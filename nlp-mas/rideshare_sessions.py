"""Reference transcripts for the existing rideshare_v1 interactive protocol."""
CATEGORIES = ['1. Safety', '2. Cleanliness', '3. Comfort', '4. Test']
HEAD = 'Rider  \tNumber of Miles     Number of Minutes    Ride Fare Amount'
LOGIN = 'Admin Login\n\nEnter your Admin id.\nEnter your Admin passcode.\n'


def session(kind, miles, minutes, base, scores):
    """Build stdin, expected stdout and expected files solely from scenario inputs."""
    inputs, out, files = [], [], {}
    def say(line=''):
        out.append(line + '\n')
    def enter(value):
        inputs.append(str(value))
    def login(retry=False, lockout=False):
        out.append(LOGIN)
        if retry or lockout:
            inputs.extend(['bad', 'bad'])
            say('Invalid username or password. Please try again.')
            say('Enter your Admin id.')
            say('Enter your Admin passcode.')
        inputs.extend(['bad', 'bad'] if lockout else ['a', 'b'])
        if lockout:
            say('Exiting RideShare')
    def result():
        return {'stdin': '\n'.join(inputs) + '\n', 'expected_stdout': ''.join(out), 'files': files}
    login(retry=kind == 'login_retry', lockout=kind == 'lockout')
    if kind == 'lockout':
        return result()
    multiple = kind in ('selection', 'independent_totals', 'averages', 'files')
    names = ['Zulu', 'Alpha'] if multiple else ['Alpha']
    minimum = 50 if kind == 'floor' else .1
    history = {name: [] for name in names}
    for name in names:
        say('Do you want to add another rideshare, y or n?')
        enter('Y')
        say('Setup rideshare information')
        for label, price in [('base fare', base), ('cost per minute', .5), ('cost per mile', 1), ('minimum flat rate', minimum)]:
            say('Enter the ' + label)
            if kind == 'pricing' and label == 'base fare':
                enter('3abc')
                say('Error: Enter a number from 0.1 to 50.0')
                enter(51)
                say('Error: Enter a number from 0.1 to 50')
            enter(price)
        say('Enter the organization name')
        enter(name)
        say()
        say(name)
        for label, price in [('baseFare', base), ('costPerMinute', .5), ('costPerMile', 1), ('minFlatRate', minimum)]:
            say(f'{label} = ${price:.2f}')
    say('Do you want to add another rideshare, y or n?')
    enter('n')
    say('\nExiting Admin Mode\n')

    def ratings(name):
        say(f'RideShare Organization {name} ratings')
        say('Survey Results')
        surveys = [r for _, _, _, r in history[name] if r]
        if not surveys:
            say('No Ratings Currently')
        else:
            say('Rating Categories:\t' + ''.join(c + '\t' for c in CATEGORIES))
            for index, survey in enumerate(surveys, 1):
                say(f'Survey: {index}\t\t' + ''.join(f'{s}\t\t' for s in survey))
        say()

    def select(name, unknown=False):
        for org in sorted(names):
            ratings(org)
        say('Enter the name of the ride share you want to use.')
        if unknown:
            enter('alpha')
            say("Error, the ride share you entered doesn't match.")
            say('Enter the name of the ride share you want to use.')
        enter(name)
        ratings(name)
        say('Enter the number of miles to your destination.')

    routes = [] if kind in ('login_retry', 'pricing', 'selection') else ['Alpha']
    if kind == 'five':
        routes *= 5
    if kind in ('averages', 'files', 'independent_totals'):
        routes = ['Zulu', 'Alpha', 'Alpha', 'Alpha']
    for i, name in enumerate(routes):
        select(name)
        if kind == 'distance':
            for value in (0, 101):
                enter(value)
                say('Error: Enter a number from 1.0 to 100')
        enter(miles)
        fare = max(minimum, base + minutes * .5 + miles)
        say('Current Ride Information')
        say(name)
        say('Thanks for riding with us\n')
        say('Rider\t\tNumber of Miles\t\tNumber of Minutes\t\tRide Fare Amount')
        say(f'{len(history[name])+1}\t\t\t{miles:.1f}\t\t\t{minutes}\t\t\t{fare:.2f}\n')
        say('Do you want to rate your rideshare experience?')
        rated = kind == 'survey' or (multiple and i != 2)
        survey = None
        if kind == 'survey':
            enter('maybe')
            say('You did not enter a y or n.')
        enter('Y' if rated else 'N')
        if rated:
            say('We want to know how your experience was on your ride today.Using the rating system 1 to 5 enter your rating for each category:')
            survey = scores if i % 2 == 0 else list(reversed(scores))
            for j, category in enumerate(CATEGORIES):
                say('Enter your rating for')
                say(category)
                if kind == 'survey' and j == 0:
                    enter('3abc')
                    say('Enter a number 1-5')
                enter(survey[j])
        else:
            say('Thanks for riding with us.')
        history[name].append((miles, minutes, fare, survey))
    select('Alpha', kind == 'selection')
    enter(-1)
    login()
    for name in sorted(names):
        rides = history[name]
        title = f'{name} Summary Report\n'
        if not rides:
            summary = title + 'There were no rides\n'
        else:
            summary = title + HEAD + '\n' + f'{len(rides)}\t\t{sum(r[0] for r in rides):.1f}\t\t{sum(r[1] for r in rides)}\t\t{sum(r[2] for r in rides):.2f}\n'
            surveys = [r[3] for r in rides if r[3]]
            if surveys:
                summary += 'Category Rating Averages\n' + ''.join(c + '\t' for c in CATEGORIES) + '\n'
                summary += ''.join(f'{sum(s[j] for s in surveys)/len(surveys):.2f}\t\t' for j in range(4)) + '\n'
            else:
                summary += 'No Ratings Currently\n'
        out.append('\n' + summary)
        if not rides or not surveys:
            say()
        files[name + '.txt'] = summary
    say('\n\nExiting RideShare Program\n')
    return result()
