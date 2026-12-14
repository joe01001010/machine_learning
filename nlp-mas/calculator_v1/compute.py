from decimal import Context, Decimal
import parser
from fractions import Fraction

def compute(node):
    if node.token_type == parser.TokenType.T_NUM:
        return Fraction(node.value)
    
    # Handle binary operators
    left = compute(node.children[0])
    right = compute(node.children[1])
    
    if node.token_type == parser.TokenType.T_PLUS:
        return left + right
    elif node.token_type == parser.TokenType.T_MINUS:
        return left - right
    elif node.token_type == parser.TokenType.T_MULT:
        return left * right
    elif node.token_type == parser.TokenType.T_DIV:
        return left / right
    
    # This should not happen for valid input
    raise Exception(f'Unexpected node type: {node.token_type}')

def main():
    import sys
    if len(sys.argv) != 2:
        print('Error: invalid input')
        sys.exit(1)
    
    expression = sys.argv[1]
    try:
        ast = parser.parse(expression)
        result = compute(ast)
        
        # Format the result as required
        if result.denominator == 1:
            print(int(result.numerator))
        else:
            precision = len(str(abs(result.numerator))) + result.denominator.bit_length() + 2
            value = Context(prec=precision).divide(Decimal(result.numerator), Decimal(result.denominator))
            print(format(value, 'f'))
    except Exception as e:
        print('Error: invalid input')
        sys.exit(1)

if __name__ == '__main__':
    main()
