using Nivara.Exceptions;
using Nivara.Helpers;
using Nivara.Operations;

namespace Nivara.Expressions;

/// <summary>
/// Binary operators for expressions
/// </summary>
internal enum BinaryOperator
{
    Add,
    Subtract,
    Multiply,
    Divide,
    Modulo,
    And,
    Or
}

/// <summary>
/// Comparison operators for expressions
/// </summary>
internal enum ComparisonOperator
{
    Equal,
    NotEqual,
    GreaterThan,
    LessThan,
    GreaterThanOrEqual,
    LessThanOrEqual
}

/// <summary>
/// Base class for column expressions used in query operations.
/// Provides the foundation for building composable query expressions.
/// </summary>
public abstract class ColumnExpression
{
    /// <summary>
    /// Gets the result type of this expression
    /// </summary>
    public virtual Type ResultType { get; private protected set; } = typeof(object);

    /// <summary>
    /// Gets the name of this expression for display purposes
    /// </summary>
    public abstract string Name { get; }

    /// <summary>
    /// Validates this expression against the provided schema
    /// </summary>
    /// <param name="schema">The schema to validate against</param>
    /// <exception cref="QuerySchemaValidationException">Thrown when the expression is invalid for the schema</exception>
    public abstract void Validate(Schema schema);

    /// <summary>
    /// Addition operator for column expressions
    /// </summary>
    /// <param name="left">The left operand</param>
    /// <param name="right">The right operand</param>
    /// <returns>A binary expression representing addition</returns>
    public static ColumnExpression operator +(ColumnExpression left, ColumnExpression right)
    {
        return new BinaryExpression(BinaryOperator.Add, left, right);
    }

    /// <summary>
    /// Subtraction operator for column expressions
    /// </summary>
    /// <param name="left">The left operand</param>
    /// <param name="right">The right operand</param>
    /// <returns>A binary expression representing subtraction</returns>
    public static ColumnExpression operator -(ColumnExpression left, ColumnExpression right)
    {
        return new BinaryExpression(BinaryOperator.Subtract, left, right);
    }

    /// <summary>
    /// Multiplication operator for column expressions
    /// </summary>
    /// <param name="left">The left operand</param>
    /// <param name="right">The right operand</param>
    /// <returns>A binary expression representing multiplication</returns>
    public static ColumnExpression operator *(ColumnExpression left, ColumnExpression right)
    {
        return new BinaryExpression(BinaryOperator.Multiply, left, right);
    }

    /// <summary>
    /// Division operator for column expressions
    /// </summary>
    /// <param name="left">The left operand</param>
    /// <param name="right">The right operand</param>
    /// <returns>A binary expression representing division</returns>
    public static ColumnExpression operator /(ColumnExpression left, ColumnExpression right)
    {
        return new BinaryExpression(BinaryOperator.Divide, left, right);
    }

    /// <summary>
    /// Modulo operator for column expressions
    /// </summary>
    /// <param name="left">The left operand</param>
    /// <param name="right">The right operand</param>
    /// <returns>A binary expression representing modulo</returns>
    public static ColumnExpression operator %(ColumnExpression left, ColumnExpression right)
    {
        return new BinaryExpression(BinaryOperator.Modulo, left, right);
    }

    /// <summary>
    /// Greater than operator for column expressions
    /// </summary>
    /// <param name="left">The left operand</param>
    /// <param name="right">The right operand</param>
    /// <returns>A comparison expression representing greater than</returns>
    public static ColumnExpression operator >(ColumnExpression left, ColumnExpression right)
    {
        return new ComparisonExpression(ComparisonOperator.GreaterThan, left, right);
    }

    /// <summary>
    /// Less than operator for column expressions
    /// </summary>
    /// <param name="left">The left operand</param>
    /// <param name="right">The right operand</param>
    /// <returns>A comparison expression representing less than</returns>
    public static ColumnExpression operator <(ColumnExpression left, ColumnExpression right)
    {
        return new ComparisonExpression(ComparisonOperator.LessThan, left, right);
    }

    /// <summary>
    /// Greater than or equal operator for column expressions
    /// </summary>
    /// <param name="left">The left operand</param>
    /// <param name="right">The right operand</param>
    /// <returns>A comparison expression representing greater than or equal</returns>
    public static ColumnExpression operator >=(ColumnExpression left, ColumnExpression right)
    {
        return new ComparisonExpression(ComparisonOperator.GreaterThanOrEqual, left, right);
    }

    /// <summary>
    /// Less than or equal operator for column expressions
    /// </summary>
    /// <param name="left">The left operand</param>
    /// <param name="right">The right operand</param>
    /// <returns>A comparison expression representing less than or equal</returns>
    public static ColumnExpression operator <=(ColumnExpression left, ColumnExpression right)
    {
        return new ComparisonExpression(ComparisonOperator.LessThanOrEqual, left, right);
    }

    /// <summary>
    /// Equality operator for column expressions
    /// </summary>
    /// <param name="left">The left operand</param>
    /// <param name="right">The right operand</param>
    /// <returns>A comparison expression representing equality</returns>
    public static ColumnExpression operator ==(ColumnExpression left, ColumnExpression right)
    {
        return new ComparisonExpression(ComparisonOperator.Equal, left, right);
    }

    /// <summary>
    /// Inequality operator for column expressions
    /// </summary>
    /// <param name="left">The left operand</param>
    /// <param name="right">The right operand</param>
    /// <returns>A comparison expression representing inequality</returns>
    public static ColumnExpression operator !=(ColumnExpression left, ColumnExpression right)
    {
        return new ComparisonExpression(ComparisonOperator.NotEqual, left, right);
    }

    /// <summary>
    /// Scalar multiplication operator
    /// </summary>
    /// <param name="left">The column expression</param>
    /// <param name="scalar">The scalar value</param>
    /// <returns>A scalar expression representing multiplication</returns>
    public static ColumnExpression operator *(ColumnExpression left, object scalar)
    {
        return new ScalarExpression(BinaryOperator.Multiply, left, scalar);
    }

    /// <summary>
    /// Scalar addition operator
    /// </summary>
    /// <param name="left">The column expression</param>
    /// <param name="scalar">The scalar value</param>
    /// <returns>A scalar expression representing addition</returns>
    public static ColumnExpression operator +(ColumnExpression left, object scalar)
    {
        return new ScalarExpression(BinaryOperator.Add, left, scalar);
    }

    /// <summary>
    /// Scalar subtraction operator
    /// </summary>
    /// <param name="left">The column expression</param>
    /// <param name="scalar">The scalar value</param>
    /// <returns>A scalar expression representing subtraction</returns>
    public static ColumnExpression operator -(ColumnExpression left, object scalar)
    {
        return new ScalarExpression(BinaryOperator.Subtract, left, scalar);
    }

    /// <summary>
    /// Scalar division operator
    /// </summary>
    /// <param name="left">The column expression</param>
    /// <param name="scalar">The scalar value</param>
    /// <returns>A scalar expression representing division</returns>
    public static ColumnExpression operator /(ColumnExpression left, object scalar)
    {
        return new ScalarExpression(BinaryOperator.Divide, left, scalar);
    }

    /// <summary>
    /// Scalar modulo operator
    /// </summary>
    /// <param name="left">The column expression</param>
    /// <param name="scalar">The scalar value</param>
    /// <returns>A scalar expression representing modulo</returns>
    public static ColumnExpression operator %(ColumnExpression left, object scalar)
    {
        return new ScalarExpression(BinaryOperator.Modulo, left, scalar);
    }

    /// <summary>
    /// Scalar comparison operator (greater than)
    /// </summary>
    /// <param name="left">The column expression</param>
    /// <param name="value">The value to compare against</param>
    /// <returns>A comparison expression</returns>
    public static ColumnExpression operator >(ColumnExpression left, object value)
    {
        return new ComparisonExpression(ComparisonOperator.GreaterThan, left, new LiteralExpression(value));
    }

    /// <summary>
    /// Scalar comparison operator (less than)
    /// </summary>
    /// <param name="left">The column expression</param>
    /// <param name="value">The value to compare against</param>
    /// <returns>A comparison expression</returns>
    public static ColumnExpression operator <(ColumnExpression left, object value)
    {
        return new ComparisonExpression(ComparisonOperator.LessThan, left, new LiteralExpression(value));
    }

    /// <summary>
    /// Scalar comparison operator (equality)
    /// </summary>
    /// <param name="left">The column expression</param>
    /// <param name="value">The value to compare against</param>
    /// <returns>A comparison expression</returns>
    public static ColumnExpression operator ==(ColumnExpression left, object value)
    {
        return new ComparisonExpression(ComparisonOperator.Equal, left, new LiteralExpression(value));
    }

    /// <summary>
    /// Scalar comparison operator (inequality)
    /// </summary>
    /// <param name="left">The column expression</param>
    /// <param name="value">The value to compare against</param>
    /// <returns>A comparison expression</returns>
    public static ColumnExpression operator !=(ColumnExpression left, object value)
    {
        return new ComparisonExpression(ComparisonOperator.NotEqual, left, new LiteralExpression(value));
    }

    /// <summary>
    /// Scalar comparison operator (greater than or equal)
    /// </summary>
    /// <param name="left">The column expression</param>
    /// <param name="value">The value to compare against</param>
    /// <returns>A comparison expression</returns>
    public static ColumnExpression operator >=(ColumnExpression left, object value)
    {
        return new ComparisonExpression(ComparisonOperator.GreaterThanOrEqual, left, new LiteralExpression(value));
    }

    /// <summary>
    /// Scalar comparison operator (less than or equal)
    /// </summary>
    /// <param name="left">The column expression</param>
    /// <param name="value">The value to compare against</param>
    /// <returns>A comparison expression</returns>
    public static ColumnExpression operator <=(ColumnExpression left, object value)
    {
        return new ComparisonExpression(ComparisonOperator.LessThanOrEqual, left, new LiteralExpression(value));
    }

    /// <summary>
    /// Required override for equality operator
    /// </summary>
    /// <param name="obj">The object to compare</param>
    /// <returns>True if equal, false otherwise</returns>
    public override bool Equals(object? obj)
    {
        return ReferenceEquals(this, obj);
    }

    /// <summary>
    /// Required override for equality operator
    /// </summary>
    /// <returns>Hash code for this expression</returns>
    public override int GetHashCode()
    {
        return base.GetHashCode();
    }

    /// <summary>
    /// Returns a string representation of this expression
    /// </summary>
    /// <returns>A string representation</returns>
    public override string ToString()
    {
        return Name;
    }
}

/// <summary>
/// Represents a reference to a column by name
/// </summary>
internal sealed class ColumnReference : ColumnExpression
{
    /// <summary>
    /// Initializes a new instance of ColumnReference
    /// </summary>
    /// <param name="columnName">The name of the column</param>
    /// <param name="resultType">The expected result type (optional)</param>
    public ColumnReference(string columnName, Type? resultType = null)
    {
        if (string.IsNullOrWhiteSpace(columnName))
            throw new ArgumentException("Column name cannot be null or whitespace", nameof(columnName));

        ColumnName = columnName;
        ResultType = resultType ?? typeof(object);
    }

    /// <summary>
    /// Gets the name of the referenced column
    /// </summary>
    public string ColumnName { get; }

    /// <inheritdoc />
    public override Type ResultType { get; private protected set; }

    /// <inheritdoc />
    public override string Name => ColumnName;

    /// <inheritdoc />
    public override void Validate(Schema schema)
    {
        if (!schema.HasColumn(ColumnName))
        {
            var availableColumns = string.Join(", ", schema.ColumnNames);
            throw new QuerySchemaValidationException($"Column '{ColumnName}' not found in schema. Available columns: {availableColumns}");
        }

        var actualType = schema.GetColumnType(ColumnName);

        // If ResultType was not explicitly set (i.e., it's object), update it to the actual schema type
        if (ResultType == typeof(object))
        {
            ResultType = actualType;
        }
        else if (ResultType != actualType)
        {
            throw new QuerySchemaValidationException($"Column '{ColumnName}' has type {actualType.Name} but expected {ResultType.Name}");
        }
    }

    /// <inheritdoc />
    public override string ToString()
    {
        return $"Col({ColumnName})";
    }
}

/// <summary>
/// Represents a literal value in an expression
/// </summary>
internal sealed class LiteralExpression : ColumnExpression
{
    /// <summary>
    /// Initializes a new instance of LiteralExpression
    /// </summary>
    /// <param name="value">The literal value</param>
    public LiteralExpression(object? value)
    {
        Value = value;
        ResultType = value?.GetType() ?? typeof(object);
    }

    /// <summary>
    /// Gets the literal value
    /// </summary>
    public object? Value { get; }

    /// <inheritdoc />
    public override Type ResultType { get; private protected set; }

    /// <inheritdoc />
    public override string Name => Value?.ToString() ?? "null";

    /// <inheritdoc />
    public override void Validate(Schema schema)
    {
        // Literals are always valid
    }

    /// <inheritdoc />
    public override string ToString()
    {
        return Value?.ToString() ?? "null";
    }
}

/// <summary>
/// Represents a binary operation between two expressions
/// </summary>
internal sealed class BinaryExpression : ColumnExpression
{
    /// <summary>
    /// Initializes a new instance of BinaryExpression
    /// </summary>
    /// <param name="operator">The binary operator</param>
    /// <param name="left">The left operand</param>
    /// <param name="right">The right operand</param>
    public BinaryExpression(BinaryOperator @operator, ColumnExpression left, ColumnExpression right)
    {
        Operator = @operator;
        Left = left ?? throw new ArgumentNullException(nameof(left));
        Right = right ?? throw new ArgumentNullException(nameof(right));

        // Determine result type based on operands
        ResultType = DetermineResultType(left.ResultType, right.ResultType);
    }

    /// <summary>
    /// Gets the binary operator
    /// </summary>
    public BinaryOperator Operator { get; }

    /// <summary>
    /// Gets the left operand
    /// </summary>
    public ColumnExpression Left { get; }

    /// <summary>
    /// Gets the right operand
    /// </summary>
    public ColumnExpression Right { get; }

    /// <inheritdoc />
    public override Type ResultType { get; private protected set; }

    /// <inheritdoc />
    public override string Name => $"({Left.Name} {GetOperatorSymbol(Operator)} {Right.Name})";

    /// <inheritdoc />
    public override void Validate(Schema schema)
    {
        Left.Validate(schema);
        Right.Validate(schema);

        // Operand result types resolve against the schema during validation (untyped column
        // references start as object), so recompute the promoted result type after they resolve.
        ResultType = DetermineResultType(Left.ResultType, Right.ResultType);

        // Validate type compatibility for arithmetic operations
        if (Operator == BinaryOperator.Add || Operator == BinaryOperator.Subtract ||
            Operator == BinaryOperator.Multiply || Operator == BinaryOperator.Divide ||
            Operator == BinaryOperator.Modulo)
        {
            if (!TypeCompatibilityValidator.AreArithmeticCompatible(Left.ResultType, Right.ResultType))
            {
                throw new QuerySchemaValidationException(
                    $"Binary {Operator} operation requires arithmetic-compatible types. " +
                    $"Left operand type: {Left.ResultType.Name}, Right operand type: {Right.ResultType.Name}");
            }
        }
    }

    private static Type DetermineResultType(Type leftType, Type rightType)
    {
        var promoted = NumericPromoter.GetPromotedType(leftType, rightType);
        if (promoted != null)
            return promoted;

        // Non-numeric pairs: same-type keeps its type (bool And/Or -> bool, etc.); mixed pairs -> object.
        return leftType == rightType ? leftType : typeof(object);
    }

    private static string GetOperatorSymbol(BinaryOperator op)
    {
        return op switch
        {
            BinaryOperator.Add => "+",
            BinaryOperator.Subtract => "-",
            BinaryOperator.Multiply => "*",
            BinaryOperator.Divide => "/",
            BinaryOperator.Modulo => "%",
            BinaryOperator.And => "&&",
            BinaryOperator.Or => "||",
            _ => op.ToString()
        };
    }
}

/// <summary>
/// Represents a comparison operation between two expressions
/// </summary>
internal sealed class ComparisonExpression : ColumnExpression
{
    /// <summary>
    /// Initializes a new instance of ComparisonExpression
    /// </summary>
    /// <param name="operator">The comparison operator</param>
    /// <param name="left">The left operand</param>
    /// <param name="right">The right operand</param>
    public ComparisonExpression(ComparisonOperator @operator, ColumnExpression left, ColumnExpression right)
    {
        Operator = @operator;
        Left = left ?? throw new ArgumentNullException(nameof(left));
        Right = right ?? throw new ArgumentNullException(nameof(right));
    }

    /// <summary>
    /// Gets the comparison operator
    /// </summary>
    public ComparisonOperator Operator { get; }

    /// <summary>
    /// Gets the left operand
    /// </summary>
    public ColumnExpression Left { get; }

    /// <summary>
    /// Gets the right operand
    /// </summary>
    public ColumnExpression Right { get; }

    /// <inheritdoc />
    public override Type ResultType => typeof(bool);

    /// <inheritdoc />
    public override string Name => $"({Left.Name} {GetOperatorSymbol(Operator)} {Right.Name})";

    /// <inheritdoc />
    public override void Validate(Schema schema)
    {
        // Validate left first so we know its resolved type
        Left.Validate(schema);

        // Validate right operand normally (literals are no-ops)
        Right.Validate(schema);

        // Validate type compatibility for comparison operations
        bool compatible = TypeCompatibilityValidator.AreComparisonCompatible(Left.ResultType, Right.ResultType);

        // If not compatible, allow literal coercion where reasonable
        if (!compatible)
        {
            if (Right is LiteralExpression lit && Left.ResultType != typeof(object) && lit.Value != null)
            {
                try
                {
                    Convert.ChangeType(lit.Value, Left.ResultType);
                    compatible = true;
                }
                catch
                {
                    // conversion failed, leave compatible=false
                }
            }

            if (!compatible && Left is LiteralExpression litLeft && Right.ResultType != typeof(object) && litLeft.Value != null)
            {
                try
                {
                    Convert.ChangeType(litLeft.Value, Right.ResultType);
                    compatible = true;
                }
                catch
                {
                    // conversion failed
                }
            }
        }

        if (!compatible)
        {
            throw new QuerySchemaValidationException(
                $"Comparison {Operator} operation requires compatible types. Left operand type: {Left.ResultType.Name}, Right operand type: {Right.ResultType.Name}");
        }

        // Validate that both operand types support comparison
        if (!TypeCompatibilityValidator.SupportsComparison(Left.ResultType))
        {
            throw new QuerySchemaValidationException(
                $"Comparison {Operator} operation: Left operand type {Left.ResultType.Name} does not support comparison operations");
        }

        if (!TypeCompatibilityValidator.SupportsComparison(Right.ResultType))
        {
            throw new QuerySchemaValidationException(
                $"Comparison {Operator} operation: Right operand type {Right.ResultType.Name} does not support comparison operations");
        }
    }

    private static string GetOperatorSymbol(ComparisonOperator op)
    {
        return op switch
        {
            ComparisonOperator.Equal => "==",
            ComparisonOperator.NotEqual => "!=",
            ComparisonOperator.GreaterThan => ">",
            ComparisonOperator.LessThan => "<",
            ComparisonOperator.GreaterThanOrEqual => ">=",
            ComparisonOperator.LessThanOrEqual => "<=",
            _ => op.ToString()
        };
    }
}

/// <summary>
/// Represents a scalar operation (column with scalar value)
/// </summary>
internal sealed class ScalarExpression : ColumnExpression
{
    /// <summary>
    /// Initializes a new instance of ScalarExpression
    /// </summary>
    /// <param name="operator">The binary operator</param>
    /// <param name="column">The column expression</param>
    /// <param name="scalar">The scalar value</param>
    public ScalarExpression(BinaryOperator @operator, ColumnExpression column, object scalar)
    {
        Operator = @operator;
        Column = column ?? throw new ArgumentNullException(nameof(column));
        Scalar = scalar;
        ResultType = ComputeResultType(column.ResultType, scalar);
    }

    /// <summary>
    /// Gets the binary operator
    /// </summary>
    public BinaryOperator Operator { get; }

    /// <summary>
    /// Gets the column expression
    /// </summary>
    public ColumnExpression Column { get; }

    /// <summary>
    /// Gets the scalar value
    /// </summary>
    public object Scalar { get; }

    /// <inheritdoc />
    public override Type ResultType { get; private protected set; }

    /// <inheritdoc />
    public override string Name => $"({Column.Name} {GetOperatorSymbol(Operator)} {Scalar})";

    /// <inheritdoc />
    public override void Validate(Schema schema)
    {
        Column.Validate(schema);

        // The column's result type resolves against the schema during validation (an untyped
        // column reference starts as object), so recompute our result type after it resolves.
        ResultType = ComputeResultType(Column.ResultType, Scalar);

        // Validate type compatibility for scalar operations
        if (Scalar != null && (Operator == BinaryOperator.Add || Operator == BinaryOperator.Subtract ||
            Operator == BinaryOperator.Multiply || Operator == BinaryOperator.Divide ||
            Operator == BinaryOperator.Modulo))
        {
            if (!TypeCompatibilityValidator.AreArithmeticCompatible(Column.ResultType, Scalar.GetType()))
            {
                throw new QuerySchemaValidationException(
                    $"Scalar {Operator} operation requires arithmetic-compatible types. " +
                    $"Column type: {Column.ResultType.Name}, Scalar type: {Scalar.GetType().Name}");
            }
        }
    }

    static Type ComputeResultType(Type columnType, object? scalar)
    {
        if (scalar == null)
            return columnType;

        return NumericPromoter.GetPromotedType(columnType, scalar.GetType()) ?? columnType;
    }

    private static string GetOperatorSymbol(BinaryOperator op)
    {
        return op switch
        {
            BinaryOperator.Add => "+",
            BinaryOperator.Subtract => "-",
            BinaryOperator.Multiply => "*",
            BinaryOperator.Divide => "/",
            BinaryOperator.Modulo => "%",
            BinaryOperator.And => "&&",
            BinaryOperator.Or => "||",
            _ => op.ToString()
        };
    }
}

/// <summary>
/// Represents a logical negation (NOT) of a boolean expression
/// </summary>
internal sealed class NotExpression : ColumnExpression
{
    /// <summary>
    /// Initializes a new instance of NotExpression
    /// </summary>
    /// <param name="operand">The boolean expression to negate</param>
    public NotExpression(ColumnExpression operand)
    {
        Operand = operand ?? throw new ArgumentNullException(nameof(operand));
    }

    /// <summary>
    /// Gets the negated operand expression
    /// </summary>
    public ColumnExpression Operand { get; }

    /// <inheritdoc />
    public override Type ResultType => typeof(bool);

    /// <inheritdoc />
    public override string Name => $"!({Operand.Name})";

    /// <inheritdoc />
    public override void Validate(Schema schema)
    {
        Operand.Validate(schema);

        if (Operand.ResultType != typeof(bool))
        {
            throw new QuerySchemaValidationException(
                $"Not operation requires a boolean operand, got {Operand.ResultType.Name}");
        }
    }

    /// <inheritdoc />
    public override string ToString() => $"!({Operand})";
}

/// <summary>
/// Represents a conditional (ternary) expression: <c>test ? trueValue : falseValue</c>.
/// The test must resolve to a boolean; the true and false branches must be type-compatible.
/// </summary>
internal sealed class ConditionalExpression : ColumnExpression
{
    /// <summary>
    /// Initializes a new ConditionalExpression
    /// </summary>
    /// <param name="test">The boolean condition</param>
    /// <param name="trueValue">The expression evaluated when test is true</param>
    /// <param name="falseValue">The expression evaluated when test is false</param>
    public ConditionalExpression(ColumnExpression test, ColumnExpression trueValue, ColumnExpression falseValue)
    {
        Test = test ?? throw new ArgumentNullException(nameof(test));
        TrueValue = trueValue ?? throw new ArgumentNullException(nameof(trueValue));
        FalseValue = falseValue ?? throw new ArgumentNullException(nameof(falseValue));

        ResultType = NumericPromoter.GetPromotedType(trueValue.ResultType, falseValue.ResultType) ?? typeof(object);
    }

    /// <summary>
    /// Gets the boolean condition expression
    /// </summary>
    public ColumnExpression Test { get; }

    /// <summary>
    /// Gets the expression evaluated when the test is true
    /// </summary>
    public ColumnExpression TrueValue { get; }

    /// <summary>
    /// Gets the expression evaluated when the test is false
    /// </summary>
    public ColumnExpression FalseValue { get; }

    /// <inheritdoc />
    public override Type ResultType { get; private protected set; }

    /// <inheritdoc />
    public override string Name => $"({Test.Name} ? {TrueValue.Name} : {FalseValue.Name})";

    /// <inheritdoc />
    public override void Validate(Schema schema)
    {
        Test.Validate(schema);
        TrueValue.Validate(schema);
        FalseValue.Validate(schema);

        if (Test.ResultType != typeof(bool))
        {
            throw new QuerySchemaValidationException(
                $"Conditional test expression must be boolean, got {Test.ResultType.Name}");
        }

        ResultType = NumericPromoter.GetPromotedType(TrueValue.ResultType, FalseValue.ResultType) ?? typeof(object);
    }

    /// <inheritdoc />
    public override string ToString() => Name;
}

/// <summary>
/// Represents a null test: true where the operand is null.
/// </summary>
internal sealed class IsNullExpression : ColumnExpression
{
    /// <summary>
    /// Initializes a new instance of IsNullExpression
    /// </summary>
    /// <param name="operand">The expression to test for null</param>
    public IsNullExpression(ColumnExpression operand)
    {
        Operand = operand ?? throw new ArgumentNullException(nameof(operand));
    }

    /// <summary>
    /// Gets the tested operand
    /// </summary>
    public ColumnExpression Operand { get; }

    /// <inheritdoc />
    public override Type ResultType => typeof(bool);

    /// <inheritdoc />
    public override string Name => $"({Operand.Name} is null)";

    /// <inheritdoc />
    public override void Validate(Schema schema)
    {
        Operand.Validate(schema);
    }

    /// <inheritdoc />
    public override string ToString() => Name;
}

/// <summary>
/// Represents a non-null test: true where the operand is not null.
/// </summary>
internal sealed class IsNotNullExpression : ColumnExpression
{
    /// <summary>
    /// Initializes a new instance of IsNotNullExpression
    /// </summary>
    /// <param name="operand">The expression to test for non-null</param>
    public IsNotNullExpression(ColumnExpression operand)
    {
        Operand = operand ?? throw new ArgumentNullException(nameof(operand));
    }

    /// <summary>
    /// Gets the tested operand
    /// </summary>
    public ColumnExpression Operand { get; }

    /// <inheritdoc />
    public override Type ResultType => typeof(bool);

    /// <inheritdoc />
    public override string Name => $"({Operand.Name} is not null)";

    /// <inheritdoc />
    public override void Validate(Schema schema)
    {
        Operand.Validate(schema);
    }

    /// <inheritdoc />
    public override string ToString() => Name;
}

/// <summary>
/// Global function for creating column references
/// </summary>
public static class ColumnExpressions
{
    /// <summary>
    /// Creates a column reference expression
    /// </summary>
    /// <param name="name">The name of the column</param>
    /// <returns>A column reference expression</returns>
    public static ColumnExpression Col(string name)
    {
        return new ColumnReference(name);
    }

    /// <summary>
    /// Creates a strongly-typed column reference expression
    /// </summary>
    /// <typeparam name="T">The expected type of the column</typeparam>
    /// <param name="name">The name of the column</param>
    /// <returns>A column reference expression</returns>
    public static ColumnExpression Col<T>(string name)
    {
        return new ColumnReference(name, typeof(T));
    }

    /// <summary>
    /// Creates a literal expression
    /// </summary>
    /// <param name="value">The literal value</param>
    /// <returns>A literal expression</returns>
    public static ColumnExpression Lit(object? value)
    {
        return new LiteralExpression(value);
    }

    /// <summary>
    /// Creates a logical negation expression
    /// </summary>
    /// <param name="operand">The boolean expression to negate</param>
    /// <returns>A not expression</returns>
    public static ColumnExpression Not(ColumnExpression operand)
    {
        return new NotExpression(operand);
    }

    /// <summary>
    /// Creates a null-test expression: true where the operand is null.
    /// </summary>
    /// <param name="operand">The expression to test for null</param>
    /// <returns>An is-null expression</returns>
    public static ColumnExpression IsNull(ColumnExpression operand)
    {
        return new IsNullExpression(operand);
    }

    /// <summary>
    /// Creates a non-null-test expression: true where the operand is not null.
    /// </summary>
    /// <param name="operand">The expression to test for non-null</param>
    /// <returns>An is-not-null expression</returns>
    public static ColumnExpression IsNotNull(ColumnExpression operand)
    {
        return new IsNotNullExpression(operand);
    }

    /// <summary>
    /// Creates a rolling-sum window expression over a source expression.
    /// </summary>
    public static ColumnExpression RollingSum(ColumnExpression source, int windowSize, int? minPeriods = null, Func<object?>? nullHandler = null)
        => new WindowExpression(WindowFunctionKind.RollingSum, source, windowSize, minPeriods, nullHandler);

    /// <summary>
    /// Creates a rolling-mean window expression over a source expression.
    /// </summary>
    public static ColumnExpression RollingMean(ColumnExpression source, int windowSize, int? minPeriods = null, Func<object?>? nullHandler = null)
        => new WindowExpression(WindowFunctionKind.RollingMean, source, windowSize, minPeriods, nullHandler);

    /// <summary>
    /// Creates a rolling-minimum window expression over a source expression.
    /// </summary>
    public static ColumnExpression RollingMin(ColumnExpression source, int windowSize, int? minPeriods = null, Func<object?>? nullHandler = null)
        => new WindowExpression(WindowFunctionKind.RollingMin, source, windowSize, minPeriods, nullHandler);

    /// <summary>
    /// Creates a rolling-maximum window expression over a source expression.
    /// </summary>
    public static ColumnExpression RollingMax(ColumnExpression source, int windowSize, int? minPeriods = null, Func<object?>? nullHandler = null)
        => new WindowExpression(WindowFunctionKind.RollingMax, source, windowSize, minPeriods, nullHandler);

    /// <summary>
    /// Creates a cumulative-sum window expression over a source expression.
    /// </summary>
    public static ColumnExpression CumulativeSum(ColumnExpression source, Func<object?>? nullHandler = null)
        => new WindowExpression(WindowFunctionKind.CumulativeSum, source, nullHandler);

    /// <summary>
    /// Creates a cumulative-maximum window expression over a source expression.
    /// </summary>
    public static ColumnExpression CumulativeMax(ColumnExpression source, Func<object?>? nullHandler = null)
        => new WindowExpression(WindowFunctionKind.CumulativeMax, source, nullHandler);

    /// <summary>
    /// Creates a cumulative-minimum window expression over a source expression.
    /// </summary>
    public static ColumnExpression CumulativeMin(ColumnExpression source, Func<object?>? nullHandler = null)
        => new WindowExpression(WindowFunctionKind.CumulativeMin, source, nullHandler);

    /// <summary>
    /// Creates a cumulative-product window expression over a source expression.
    /// </summary>
    public static ColumnExpression CumulativeProduct(ColumnExpression source, Func<object?>? nullHandler = null)
        => new WindowExpression(WindowFunctionKind.CumulativeProduct, source, nullHandler);

    /// <summary>
    /// Creates a running count-of-non-null window expression over a source expression.
    /// </summary>
    public static ColumnExpression CumulativeCount(ColumnExpression source)
        => new WindowExpression(WindowFunctionKind.CumulativeCount, source);

    /// <summary>
    /// Creates a shift (lag) window expression over a source expression.
    /// </summary>
    public static ColumnExpression Shift(ColumnExpression source, int periods, object? fillValue = null)
        => new WindowExpression(WindowFunctionKind.Shift, source, periods, fillValue);

    /// <summary>
    /// Creates a lead window expression over a source expression.
    /// </summary>
    public static ColumnExpression Lead(ColumnExpression source, int periods, object? fillValue = null)
        => new WindowExpression(WindowFunctionKind.Lead, source, periods, fillValue);

    /// <summary>
    /// Creates a row-number window expression. With no partition or order keys the numbering
    /// is sequential over all rows.
    /// </summary>
    public static ColumnExpression RowNumber(IReadOnlyList<ColumnExpression>? partitionBy = null, IReadOnlyList<SortExpressionKey>? orderBy = null)
        => new WindowExpression(WindowFunctionKind.RowNumber, partitionBy, orderBy ?? Array.Empty<SortExpressionKey>());

    /// <summary>
    /// Creates a standard-rank window expression (gaps on ties).
    /// </summary>
    public static ColumnExpression Rank(IReadOnlyList<SortExpressionKey> orderBy, IReadOnlyList<ColumnExpression>? partitionBy = null)
        => new WindowExpression(WindowFunctionKind.Rank, partitionBy, orderBy);

    /// <summary>
    /// Creates a dense-rank window expression (no gaps on ties).
    /// </summary>
    public static ColumnExpression DenseRank(IReadOnlyList<SortExpressionKey> orderBy, IReadOnlyList<ColumnExpression>? partitionBy = null)
        => new WindowExpression(WindowFunctionKind.DenseRank, partitionBy, orderBy);

    /// <summary>
    /// Creates a percent-rank window expression.
    /// </summary>
    public static ColumnExpression PercentRank(IReadOnlyList<SortExpressionKey> orderBy, IReadOnlyList<ColumnExpression>? partitionBy = null)
        => new WindowExpression(WindowFunctionKind.PercentRank, partitionBy, orderBy);

    /// <summary>
    /// Creates a broadcast quantile aggregate expression: computes the q-th quantile of the
    /// source expression over the whole column and broadcasts the scalar result to every row.
    /// </summary>
    /// <param name="source">The source expression to aggregate</param>
    /// <param name="q">The quantile to compute, in [0, 1]</param>
    /// <returns>A window expression whose result is the q-th quantile repeated in every row</returns>
    public static ColumnExpression Quantile(ColumnExpression source, double q)
        => new WindowExpression(WindowFunctionKind.Quantile, source, q);

    /// <summary>
    /// Creates a broadcast median aggregate expression: computes the median of the source
    /// expression over the whole column and broadcasts the scalar result to every row.
    /// </summary>
    /// <param name="source">The source expression to aggregate</param>
    /// <returns>A window expression whose result is the median repeated in every row</returns>
    public static ColumnExpression Median(ColumnExpression source)
        => new WindowExpression(WindowFunctionKind.Median, source, 0.5d);

    /// <summary>
    /// Creates a conditional (ternary) expression: <c>test ? trueValue : falseValue</c>
    /// </summary>
    /// <param name="test">The boolean condition expression</param>
    /// <param name="trueValue">The expression evaluated when test is true</param>
    /// <param name="falseValue">The expression evaluated when test is false</param>
    /// <returns>A conditional expression</returns>
    public static ColumnExpression Conditional(ColumnExpression test, ColumnExpression trueValue, ColumnExpression falseValue)
        => new ConditionalExpression(test, trueValue, falseValue);
}
