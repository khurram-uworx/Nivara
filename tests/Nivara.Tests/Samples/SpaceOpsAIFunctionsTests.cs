using Microsoft.Extensions.AI;
using Nivara.AI;
using Nivara.Samples;
using NUnit.Framework;
using System.Text.Json;

namespace Nivara.Tests.Samples;

[TestFixture]
public class SpaceOpsAIFunctionsTests
{
    [Test]
    public void CreateAll_ReturnsDistinctToolsWithCaveatedDescriptions()
    {
        var tools = SpaceOpsAIFunctions.CreateAll();

        Assert.That(tools.Select(t => t.Name), Is.EquivalentTo(new[]
        {
            SpaceOpsAIFunctions.NearestReferenceToolName,
            SpaceOpsAIFunctions.MembershipToolName,
            SpaceOpsAIFunctions.PopulationShiftToolName,
            SpaceOpsAIFunctions.CompareChoiceLogitsToolName,
            SpaceOpsAIFunctions.KnnOutlierScoresToolName,
            SpaceOpsAIFunctions.LeaveOneOutCentroidDistancesToolName
        }));

        foreach (var tool in tools)
        {
            Assert.That(tool.Description, Does.Contain("not a posterior"), $"{tool.Name} description");
            Assert.That(tool.JsonSchema.GetProperty("type").GetString(), Is.EqualTo("object"));
        }

        var shiftTool = tools.Single(t => t.Name == SpaceOpsAIFunctions.PopulationShiftToolName);
        Assert.That(shiftTool.Description, Does.Contain("p-value is not P(shifted)"));

        var knnTool = tools.Single(t => t.Name == SpaceOpsAIFunctions.KnnOutlierScoresToolName);
        Assert.That(knnTool.Description, Does.Contain("larger means more isolated"));

        var centroidTool = tools.Single(t => t.Name == SpaceOpsAIFunctions.LeaveOneOutCentroidDistancesToolName);
        Assert.That(centroidTool.Description, Does.Contain("leave-one-out centroid"));
    }

    [Test]
    public void ToolSchemas_ExposeFlatArrayParametersAndOptionalDefaults()
    {
        var nearest = SpaceOpsAIFunctions.CreateNearestReferenceTool();
        var nearestSchema = nearest.JsonSchema;
        AssertPropertyType(nearestSchema, "query", "array", "number");
        AssertPropertyType(nearestSchema, "referenceLabelIndices", "array", "integer");
        AssertPropertyType(nearestSchema, "referencesFlat", "array", "number");
        AssertPropertyType(nearestSchema, "labels", "array", "string");
        AssertPropertyType(nearestSchema, "distance", "string", null);
        Assert.That(RequiredParameters(nearestSchema), Is.EquivalentTo(new[]
        {
            "query", "referenceLabelIndices", "referencesFlat", "labels"
        }));

        var membership = SpaceOpsAIFunctions.CreateMembershipTool();
        var membershipSchema = membership.JsonSchema;
        AssertPropertyType(membershipSchema, "candidate", "array", "number");
        AssertPropertyType(membershipSchema, "membersFlat", "array", "number");
        AssertPropertyType(membershipSchema, "k", "integer", null);
        AssertPropertyType(membershipSchema, "quantile", "number", null);
        Assert.That(RequiredParameters(membershipSchema), Is.EquivalentTo(new[] { "candidate", "membersFlat" }));
        Assert.That(membershipSchema.GetProperty("properties").TryGetProperty("cancellationToken", out _), Is.False);

        var shift = SpaceOpsAIFunctions.CreatePopulationShiftTool();
        var shiftSchema = shift.JsonSchema;
        AssertPropertyType(shiftSchema, "aFlat", "array", "number");
        AssertPropertyType(shiftSchema, "bFlat", "array", "number");
        AssertPropertyType(shiftSchema, "dimensions", "integer", null);
        AssertPropertyType(shiftSchema, "bandwidth", "number", null);
        AssertPropertyType(shiftSchema, "permutations", "integer", null);
        AssertPropertyType(shiftSchema, "seed", "integer", null);
        AssertPropertyType(shiftSchema, "alpha", "number", null);
        AssertPropertyType(shiftSchema, "maxRowsPerPopulation", "integer", null);
        AssertPropertyType(shiftSchema, "maxCombinedRows", "integer", null);
        Assert.That(RequiredParameters(shiftSchema), Is.EquivalentTo(new[] { "aFlat", "bFlat", "dimensions" }));

        var compare = SpaceOpsAIFunctions.CreateCompareChoiceLogitsTool();
        var compareSchema = compare.JsonSchema;
        AssertPropertyType(compareSchema, "baseOptions", "array", "string");
        AssertPropertyType(compareSchema, "baseLogitsFlat", "array", "number");
        AssertPropertyType(compareSchema, "variantOptions", "array", "string");
        AssertPropertyType(compareSchema, "variantLogitsFlat", "array", "number");
        AssertPropertyType(compareSchema, "rowCount", "integer", null);
        AssertPropertyType(compareSchema, "atol", "number", null);
        Assert.That(RequiredParameters(compareSchema), Is.EquivalentTo(new[]
        {
            "baseOptions", "baseLogitsFlat", "variantOptions", "variantLogitsFlat", "rowCount"
        }));

        var knn = SpaceOpsAIFunctions.CreateKnnOutlierScoresTool();
        var knnSchema = knn.JsonSchema;
        AssertPropertyType(knnSchema, "vectorsFlat", "array", "number");
        AssertPropertyType(knnSchema, "dimensions", "integer", null);
        AssertPropertyType(knnSchema, "k", "integer", null);
        Assert.That(RequiredParameters(knnSchema), Is.EquivalentTo(new[] { "vectorsFlat", "dimensions" }));
        Assert.That(knnSchema.GetProperty("properties").TryGetProperty("cancellationToken", out _), Is.False);

        var centroid = SpaceOpsAIFunctions.CreateLeaveOneOutCentroidDistancesTool();
        var centroidSchema = centroid.JsonSchema;
        AssertPropertyType(centroidSchema, "vectorsFlat", "array", "number");
        AssertPropertyType(centroidSchema, "dimensions", "integer", null);
        Assert.That(RequiredParameters(centroidSchema), Is.EquivalentTo(new[] { "vectorsFlat", "dimensions" }));
        Assert.That(centroidSchema.GetProperty("properties").TryGetProperty("cancellationToken", out _), Is.False);
        Assert.That(centroidSchema.GetProperty("properties").TryGetProperty("k", out _), Is.False);
    }

    [Test]
    public void ToolSchemas_ExposeCanonicalDistanceEnumAndShapeConstraints()
    {
        var nearest = SpaceOpsAIFunctions.CreateNearestReferenceTool().JsonSchema;
        AssertStringEnum(nearest, "distance", "cosine", "dotProduct", "squaredEuclidean");
        AssertMinItems(nearest, "query", 1);
        AssertMinItems(nearest, "referencesFlat", 1);
        AssertMinItems(nearest, "referenceLabelIndices", 1);
        AssertMinItems(nearest, "labels", 2);

        var membership = SpaceOpsAIFunctions.CreateMembershipTool().JsonSchema;
        AssertMinItems(membership, "candidate", 1);
        AssertMinItems(membership, "membersFlat", 2);
        AssertMinimum(membership, "k", 0);
        AssertMinimum(membership, "quantile", 0);
        AssertMaximum(membership, "quantile", 1);

        var shift = SpaceOpsAIFunctions.CreatePopulationShiftTool().JsonSchema;
        AssertMinItems(shift, "aFlat", 2);
        AssertMinItems(shift, "bFlat", 2);
        AssertMinimum(shift, "dimensions", 1);
        AssertExclusiveMinimum(shift, "bandwidth", 0);
        AssertMinimum(shift, "permutations", 19);
        AssertExclusiveMinimum(shift, "alpha", 0);
        AssertExclusiveMaximum(shift, "alpha", 1);
        AssertMinimum(shift, "maxRowsPerPopulation", 1);
        AssertMinimum(shift, "maxCombinedRows", 2);

        var compare = SpaceOpsAIFunctions.CreateCompareChoiceLogitsTool().JsonSchema;
        AssertMinItems(compare, "baseOptions", 1);
        AssertMinItems(compare, "baseLogitsFlat", 2);
        AssertMinItems(compare, "variantOptions", 1);
        AssertMinItems(compare, "variantLogitsFlat", 2);
        AssertMinimum(compare, "rowCount", 1);
        AssertMinimum(compare, "atol", 0);

        var knn = SpaceOpsAIFunctions.CreateKnnOutlierScoresTool().JsonSchema;
        AssertMinItems(knn, "vectorsFlat", 2);
        AssertMinimum(knn, "dimensions", 1);
        AssertMinimum(knn, "k", 1);

        var centroid = SpaceOpsAIFunctions.CreateLeaveOneOutCentroidDistancesTool().JsonSchema;
        AssertMinItems(centroid, "vectorsFlat", 2);
        AssertMinimum(centroid, "dimensions", 1);
    }

    [Test]
    public async Task NearestReferenceTool_Invoke_ParsesFlatArraysAndMatchesSpaceOps()
    {
        float[] query = [1f, 0f];
        int[] indices = [0, 1, 2];
        float[] referencesFlat = [1f, 0f, 0f, 1f, -1f, 0f];
        string[] labels = ["a", "b", "c"];
        var expected = SpaceOps.NearestReference(query, indices, Rows(referencesFlat, 2), labels);

        var json = await InvokeJsonAsync(
            SpaceOpsAIFunctions.CreateNearestReferenceTool(),
            new { query, referenceLabelIndices = indices, referencesFlat, labels });

        Assert.That(json.GetProperty("label").GetString(), Is.EqualTo(expected.Label));
        Assert.That(json.GetProperty("labelIndex").GetInt32(), Is.EqualTo(expected.LabelIndex));
        Assert.That(json.GetProperty("margin").GetDouble(), Is.EqualTo(expected.Margin).Within(1e-12));
        Assert.That(json.GetProperty("bestScore").GetDouble(), Is.EqualTo(expected.BestScore).Within(1e-12));
        Assert.That(json.GetProperty("secondBestScore").GetDouble(), Is.EqualTo(expected.SecondBestScore).Within(1e-12));
        Assert.That(json.GetProperty("semantics").GetString(), Does.Contain("not a posterior"));
    }

    [Test]
    public async Task NearestReferenceTool_DotProductAndSquaredEuclidean_SelectExpectedLabels()
    {
        var tool = SpaceOpsAIFunctions.CreateNearestReferenceTool();
        float[] query = [1f, 0f];
        int[] indices = [0, 1];
        string[] labels = ["a", "b"];

        var dot = await InvokeJsonAsync(tool, new
        {
            query,
            referenceLabelIndices = indices,
            referencesFlat = new[] { 2f, 0f, 0f, 3f },
            labels,
            distance = "dotProduct"
        });
        Assert.That(dot.GetProperty("label").GetString(), Is.EqualTo("a"));
        Assert.That(dot.GetProperty("bestScore").GetDouble(), Is.EqualTo(2d).Within(1e-12));

        var squared = await InvokeJsonAsync(tool, new
        {
            query,
            referenceLabelIndices = indices,
            referencesFlat = new[] { 1f, 0f, 3f, 0f },
            labels,
            distance = "squaredEuclidean"
        });
        Assert.That(squared.GetProperty("label").GetString(), Is.EqualTo("a"));
    }

    [Test]
    public async Task NearestReferenceTool_DistanceAliases_AcceptedForBackwardCompatibility()
    {
        var tool = SpaceOpsAIFunctions.CreateNearestReferenceTool();
        float[] query = [1f, 0f];
        int[] indices = [0, 1];
        string[] labels = ["a", "b"];
        float[] referencesFlat = [2f, 0f, 0f, 3f];

        var dotAlias = await InvokeJsonAsync(tool, new
        {
            query,
            referenceLabelIndices = indices,
            referencesFlat,
            labels,
            distance = "dot"
        });
        Assert.That(dotAlias.GetProperty("label").GetString(), Is.EqualTo("a"));

        var dotUnderscore = await InvokeJsonAsync(tool, new
        {
            query,
            referenceLabelIndices = indices,
            referencesFlat,
            labels,
            distance = "dot_product"
        });
        Assert.That(dotUnderscore.GetProperty("label").GetString(), Is.EqualTo("a"));

        var squaredAlias = await InvokeJsonAsync(tool, new
        {
            query,
            referenceLabelIndices = indices,
            referencesFlat = new[] { 1f, 0f, 3f, 0f },
            labels,
            distance = "squared_euclidean"
        });
        Assert.That(squaredAlias.GetProperty("label").GetString(), Is.EqualTo("a"));
    }

    [Test]
    public async Task MembershipTool_Invoke_MatchesSpaceOpsAndReportsCaveat()
    {
        float[] candidate = [1f, 0f];
        float[] membersFlat = [1f, 0f, 0.99f, 0.01f, 0f, 1f, -1f, 0f];
        var members = Rows(membersFlat, 2);
        var expected = SpaceOps.MembershipByKnnDistance(candidate, members, k: 1, quantile: 0.5);

        var json = await InvokeJsonAsync(
            SpaceOpsAIFunctions.CreateMembershipTool(),
            new { candidate, membersFlat, k = 1, quantile = 0.5 });

        Assert.That(json.GetProperty("isMember").GetBoolean(), Is.EqualTo(expected.IsMember));
        Assert.That(json.GetProperty("distance").GetDouble(), Is.EqualTo(expected.Distance).Within(1e-12));
        Assert.That(json.GetProperty("referenceCutoff").GetDouble(), Is.EqualTo(expected.ReferenceCutoff).Within(1e-12));
        Assert.That(json.GetProperty("k").GetInt32(), Is.EqualTo(expected.K));
        Assert.That(json.GetProperty("quantile").GetDouble(), Is.EqualTo(expected.Quantile).Within(1e-12));
        Assert.That(json.GetProperty("semantics").GetString(), Does.Contain("not a posterior"));
    }

    [Test]
    public async Task PopulationShiftTool_Invoke_IsDeterministicAndReportsNotPShifted()
    {
        float[] aFlat = [0f, 0f, 0.1f, 0f];
        float[] bFlat = [5f, 5f, 5.1f, 5f];
        var expected = SpaceOps.PopulationShiftRbfMmd(
            Rows(aFlat, 2),
            Rows(bFlat, 2),
            bandwidth: 1.0,
            permutations: 99,
            seed: 7,
            alpha: 0.05,
            new PopulationShiftLimits());

        var tool = SpaceOpsAIFunctions.CreatePopulationShiftTool();
        var args = new
        {
            aFlat,
            bFlat,
            dimensions = 2,
            permutations = 99,
            seed = 7
        };
        var first = await InvokeJsonAsync(tool, args);
        var second = await InvokeJsonAsync(tool, args);

        Assert.That(first.GetProperty("shifted").GetBoolean(), Is.EqualTo(expected.Shifted));
        Assert.That(first.GetProperty("pValue").GetDouble(), Is.EqualTo(expected.PValue).Within(1e-12));
        Assert.That(first.GetProperty("effectSize").GetDouble(), Is.EqualTo(expected.EffectSize).Within(1e-12));
        Assert.That(first.GetProperty("permutations").GetInt32(), Is.EqualTo(99));
        Assert.That(first.GetProperty("bandwidth").GetDouble(), Is.EqualTo(1d).Within(1e-12));
        Assert.That(first.GetProperty("alpha").GetDouble(), Is.EqualTo(0.05).Within(1e-12));
        Assert.That(first.GetProperty("semantics").GetString(), Does.Contain("p-value is not P(shifted)"));
        Assert.That(first.GetProperty("pValue").GetDouble(), Is.EqualTo(second.GetProperty("pValue").GetDouble()));
    }

    [Test]
    public async Task CompareChoiceLogitsTool_Invoke_IncludesImplicitNoneAndMatchesSpaceOps()
    {
        string[] baseOptions = ["a", "b"];
        double[] baseFlat = [2, 1, 0, 0, 0, 5];
        string[] variantOptions = ["a", "b"];
        double[] variantFlat = [2.0, 1.1, 0.2, 0, 0, 5];
        var expected = SpaceOps.CompareChoiceLogits(baseOptions, baseFlat, variantOptions, variantFlat, rowCount: 2, atol: 0.01);

        var json = await InvokeJsonAsync(
            SpaceOpsAIFunctions.CreateCompareChoiceLogitsTool(),
            new
            {
                baseOptions,
                baseLogitsFlat = baseFlat,
                variantOptions,
                variantLogitsFlat = variantFlat,
                rowCount = 2,
                atol = 0.01
            });

        Assert.That(json.GetProperty("sameOptionSet").GetBoolean(), Is.EqualTo(expected.SameOptionSet));
        Assert.That(json.GetProperty("comparedOptions").EnumerateArray().Select(e => e.GetString()).ToArray(),
            Is.EqualTo(new[] { "a", "b", "none" }));
        var rows = json.GetProperty("rows");
        Assert.That(rows.GetArrayLength(), Is.EqualTo(2));
        Assert.That(rows[0].GetProperty("baseChoice").GetString(), Is.EqualTo("a"));
        Assert.That(rows[0].GetProperty("variantChoice").GetString(), Is.EqualTo("a"));
        Assert.That(rows[0].GetProperty("choiceChanged").GetBoolean(), Is.False);
        Assert.That(rows[1].GetProperty("baseChoice").GetString(), Is.EqualTo("none"));
        Assert.That(rows[1].GetProperty("variantChoice").GetString(), Is.EqualTo("none"));
        Assert.That(rows[1].GetProperty("maxSharedLogitDelta").GetDouble(), Is.EqualTo(0d).Within(1e-12));
        Assert.That(rows[1].GetProperty("sharedScoresUnchanged").GetBoolean(), Is.True);
    }

    [Test]
    public async Task NearestReferenceTool_InvalidInputs_ThrowClearErrors()
    {
        var tool = SpaceOpsAIFunctions.CreateNearestReferenceTool();

        var badDistance = await AssertThrowsToolAsync<ArgumentException>(tool, new
        {
            query = new[] { 1f, 0f },
            referenceLabelIndices = new[] { 0, 1 },
            referencesFlat = new[] { 1f, 0f, 0f, 1f },
            labels = new[] { "a", "b" },
            distance = "manhattan"
        });
        Assert.That(badDistance.Message, Does.Contain("Unknown distance"));

        var ragged = await AssertThrowsToolAsync<ArgumentException>(tool, new
        {
            query = new[] { 1f, 0f },
            referenceLabelIndices = new[] { 0, 1 },
            referencesFlat = new[] { 1f, 0f, 0f },
            labels = new[] { "a", "b" }
        });
        Assert.That(ragged.Message, Does.Contain("not a multiple of vector dimension 2"));

        var countMismatch = await AssertThrowsToolAsync<ArgumentException>(tool, new
        {
            query = new[] { 1f, 0f },
            referenceLabelIndices = new[] { 0 },
            referencesFlat = new[] { 1f, 0f, 0f, 1f },
            labels = new[] { "a", "b" }
        });
        Assert.That(countMismatch.Message, Does.Contain("must match referenceLabelIndices"));
    }

    [Test]
    public async Task MembershipTool_InvalidInputs_ThrowClearErrors()
    {
        var tool = SpaceOpsAIFunctions.CreateMembershipTool();

        var emptyCandidate = await AssertThrowsToolAsync<ArgumentException>(tool, new
        {
            candidate = Array.Empty<float>(),
            membersFlat = new[] { 1f, 0f, 0f, 1f }
        });
        Assert.That(emptyCandidate.Message, Does.Contain("non-empty"));

        var ragged = await AssertThrowsToolAsync<ArgumentException>(tool, new
        {
            candidate = new[] { 1f, 0f },
            membersFlat = new[] { 1f, 0f, 0f }
        });
        Assert.That(ragged.Message, Does.Contain("not a multiple of vector dimension 2"));

        var tooFewMembers = await AssertThrowsToolAsync<ArgumentException>(tool, new
        {
            candidate = new[] { 1f, 0f },
            membersFlat = new[] { 1f, 0f }
        });
        Assert.That(tooFewMembers.Message, Does.Contain("at least two members"));
    }

    [Test]
    public async Task PopulationShiftTool_InvalidInputs_ThrowClearErrors()
    {
        var tool = SpaceOpsAIFunctions.CreatePopulationShiftTool();

        var badDimensions = await AssertThrowsToolAsync<ArgumentOutOfRangeException>(tool, new
        {
            aFlat = new[] { 1f, 0f },
            bFlat = new[] { 1f, 0f },
            dimensions = 0
        });
        Assert.That(badDimensions.Message, Does.Contain("dimension must be positive"));

        var ragged = await AssertThrowsToolAsync<ArgumentException>(tool, new
        {
            aFlat = new[] { 1f, 0f, 0f },
            bFlat = new[] { 1f, 0f },
            dimensions = 2
        });
        Assert.That(ragged.Message, Does.Contain("not a multiple of vector dimension 2"));

        var badPermutations = await AssertThrowsToolAsync<ArgumentOutOfRangeException>(tool, new
        {
            aFlat = new[] { 1f, 0f, 1f, 0f },
            bFlat = new[] { 0f, 1f, 0f, 1f },
            dimensions = 2,
            permutations = 5
        });
        Assert.That(badPermutations.Message, Does.Contain("At least 19 permutations"));
    }

    [Test]
    public async Task CompareChoiceLogitsTool_InvalidInputs_ThrowClearErrors()
    {
        var tool = SpaceOpsAIFunctions.CreateCompareChoiceLogitsTool();

        var badLength = await AssertThrowsToolAsync<ArgumentException>(tool, new
        {
            baseOptions = new[] { "a", "b" },
            baseLogitsFlat = new[] { 1.0, 2.0 },
            variantOptions = new[] { "a", "b" },
            variantLogitsFlat = new[] { 1.0, 2.0, 0.0 },
            rowCount = 1
        });
        Assert.That(badLength.Message, Does.Contain("Base logits must have 1 rows of 3 values"));

        var reservedNone = await AssertThrowsToolAsync<ArgumentException>(tool, new
        {
            baseOptions = new[] { "a", "none" },
            baseLogitsFlat = new[] { 1.0, 2.0, 0.0 },
            variantOptions = new[] { "a", "b" },
            variantLogitsFlat = new[] { 1.0, 2.0, 0.0 },
            rowCount = 1
        });
        Assert.That(reservedNone.Message, Does.Contain("none"));

        var zeroRows = await AssertThrowsToolAsync<ArgumentOutOfRangeException>(tool, new
        {
            baseOptions = new[] { "a", "b" },
            baseLogitsFlat = Array.Empty<double>(),
            variantOptions = new[] { "a", "b" },
            variantLogitsFlat = Array.Empty<double>(),
            rowCount = 0
        });
        Assert.That(zeroRows.Message, Does.Contain("At least one state row"));
    }

    [Test]
    public async Task KnnOutlierScoresTool_Invoke_MatchesSpaceOpsAndPreservesOrder()
    {
        float[] vectorsFlat = [0f, 1f, 2f, 10f];
        var vectors = Rows(vectorsFlat, 1);
        var expected = SpaceOps.KnnOutlierScores(vectors, k: 2);

        var json = await InvokeJsonAsync(
            SpaceOpsAIFunctions.CreateKnnOutlierScoresTool(),
            new { vectorsFlat, dimensions = 1, k = 2 });

        Assert.That(json.ValueKind, Is.EqualTo(JsonValueKind.Object));
        var scores = json.GetProperty("scores");
        Assert.That(scores.GetArrayLength(), Is.EqualTo(expected.Scores.Count));
        for (int i = 0; i < expected.Scores.Count; i++)
            Assert.That(scores[i].GetDouble(), Is.EqualTo(expected.Scores[i]).Within(1e-12), $"index {i}");
        Assert.That(json.GetProperty("semantics").GetString(), Does.Contain("not a posterior"));
        Assert.That(json.GetProperty("semantics").GetString(), Does.Contain("larger means more isolated"));
    }

    [Test]
    public async Task KnnOutlierScoresTool_DefaultK_MatchesSpaceOps()
    {
        float[] vectorsFlat = [0f, 0f, 1f, 0f, 0f, 1f, 5f, 5f, 5.1f, 5f, 4.9f, 5f];
        var vectors = Rows(vectorsFlat, 2);
        var expected = SpaceOps.KnnOutlierScores(vectors);

        var json = await InvokeJsonAsync(
            SpaceOpsAIFunctions.CreateKnnOutlierScoresTool(),
            new { vectorsFlat, dimensions = 2 });

        var scores = json.GetProperty("scores");
        Assert.That(scores.GetArrayLength(), Is.EqualTo(expected.Scores.Count));
        for (int i = 0; i < expected.Scores.Count; i++)
            Assert.That(scores[i].GetDouble(), Is.EqualTo(expected.Scores[i]).Within(1e-12), $"index {i}");
    }

    [Test]
    public async Task LeaveOneOutCentroidDistancesTool_Invoke_MatchesSpaceOpsAndPreservesOrder()
    {
        float[] vectorsFlat = [0f, 0f, 2f, 0f, 0f, 2f];
        var vectors = Rows(vectorsFlat, 2);
        var expected = SpaceOps.LeaveOneOutCentroidDistances(vectors);

        var json = await InvokeJsonAsync(
            SpaceOpsAIFunctions.CreateLeaveOneOutCentroidDistancesTool(),
            new { vectorsFlat, dimensions = 2 });

        Assert.That(json.ValueKind, Is.EqualTo(JsonValueKind.Object));
        var distances = json.GetProperty("distances");
        Assert.That(distances.GetArrayLength(), Is.EqualTo(expected.Distances.Count));
        for (int i = 0; i < expected.Distances.Count; i++)
            Assert.That(distances[i].GetDouble(), Is.EqualTo(expected.Distances[i]).Within(1e-12), $"index {i}");
        Assert.That(json.GetProperty("semantics").GetString(), Does.Contain("not a posterior"));
        Assert.That(json.GetProperty("semantics").GetString(), Does.Contain("centroid"));
    }

    [Test]
    public async Task KnnOutlierScoresTool_InvalidInputs_ThrowClearErrors()
    {
        var tool = SpaceOpsAIFunctions.CreateKnnOutlierScoresTool();

        var nullFlat = await AssertThrowsToolAsync<ArgumentNullException>(tool, new
        {
            vectorsFlat = (float[]?)null,
            dimensions = 2
        });
        Assert.That(nullFlat.ParamName, Is.EqualTo("vectorsFlat"));

        var badDimensions = await AssertThrowsToolAsync<ArgumentOutOfRangeException>(tool, new
        {
            vectorsFlat = new[] { 1f, 0f },
            dimensions = 0
        });
        Assert.That(badDimensions.ParamName, Is.EqualTo("dimensions"));

        var ragged = await AssertThrowsToolAsync<ArgumentException>(tool, new
        {
            vectorsFlat = new[] { 1f, 0f, 0f },
            dimensions = 2
        });
        Assert.That(ragged.Message, Does.Contain("not a multiple of vector dimension 2"));

        var tooFewRows = await AssertThrowsToolAsync<ArgumentException>(tool, new
        {
            vectorsFlat = new[] { 1f, 0f },
            dimensions = 2
        });
        Assert.That(tooFewRows.Message, Does.Contain("at least two rows"));

        var badKLow = await AssertThrowsToolAsync<ArgumentOutOfRangeException>(tool, new
        {
            vectorsFlat = new[] { 1f, 0f, 0f, 1f, 1f, 1f },
            dimensions = 2,
            k = 0
        });
        Assert.That(badKLow.ParamName, Is.EqualTo("k"));

        var badKHigh = await AssertThrowsToolAsync<ArgumentOutOfRangeException>(tool, new
        {
            vectorsFlat = new[] { 1f, 0f, 0f, 1f, 1f, 1f },
            dimensions = 2,
            k = 3
        });
        Assert.That(badKHigh.ParamName, Is.EqualTo("k"));
    }

    [Test]
    public async Task LeaveOneOutCentroidDistancesTool_InvalidInputs_ThrowClearErrors()
    {
        var tool = SpaceOpsAIFunctions.CreateLeaveOneOutCentroidDistancesTool();

        var nullFlat = await AssertThrowsToolAsync<ArgumentNullException>(tool, new
        {
            vectorsFlat = (float[]?)null,
            dimensions = 2
        });
        Assert.That(nullFlat.ParamName, Is.EqualTo("vectorsFlat"));

        var badDimensions = await AssertThrowsToolAsync<ArgumentOutOfRangeException>(tool, new
        {
            vectorsFlat = new[] { 1f, 0f },
            dimensions = 0
        });
        Assert.That(badDimensions.ParamName, Is.EqualTo("dimensions"));

        var ragged = await AssertThrowsToolAsync<ArgumentException>(tool, new
        {
            vectorsFlat = new[] { 1f, 0f, 0f },
            dimensions = 2
        });
        Assert.That(ragged.Message, Does.Contain("not a multiple of vector dimension 2"));

        var tooFewRows = await AssertThrowsToolAsync<ArgumentException>(tool, new
        {
            vectorsFlat = new[] { 1f, 0f },
            dimensions = 2
        });
        Assert.That(tooFewRows.Message, Does.Contain("at least two rows"));
    }

    [Test]
    public async Task Tool_InvokeMissingRequiredArgument_Throws()
    {
        var tool = SpaceOpsAIFunctions.CreateNearestReferenceTool();
        var args = new AIFunctionArguments { ["labels"] = new[] { "a", "b" } };

        var ex = await Assert.CatchAsync<Exception>(async () => await tool.InvokeAsync(args));
        Assert.That(ex!.Message, Does.Contain("query"));
    }

    static AIFunctionArguments Args(object values)
    {
        var root = JsonSerializer.SerializeToElement(values);
        var args = new AIFunctionArguments();
        foreach (var property in root.EnumerateObject())
            args[property.Name] = property.Value;
        return args;
    }

    static async Task<JsonElement> InvokeJsonAsync(AIFunction tool, object values)
    {
        var result = await tool.InvokeAsync(Args(values));
        return result is JsonElement element ? element : JsonSerializer.SerializeToElement(result);
    }

    static async Task<T> AssertThrowsToolAsync<T>(AIFunction tool, object values) where T : Exception
    {
        var ex = await Assert.ThrowsAsync<T>(async () => await tool.InvokeAsync(Args(values)));
        return ex!;
    }

    static ReadOnlyMemory<float>[] Rows(float[] flat, int dimensions)
    {
        var rows = new ReadOnlyMemory<float>[flat.Length / dimensions];
        for (int i = 0; i < rows.Length; i++)
            rows[i] = flat.AsMemory(i * dimensions, dimensions);
        return rows;
    }

    static void AssertPropertyType(JsonElement schema, string name, string type, string? itemType)
    {
        var properties = schema.GetProperty("properties");
        Assert.That(properties.TryGetProperty(name, out var property), Is.True, $"missing property {name}");
        Assert.That(property.GetProperty("type").GetString(), Is.EqualTo(type), $"property {name} type");
        if (itemType is not null)
        {
            Assert.That(property.GetProperty("items").GetProperty("type").GetString(), Is.EqualTo(itemType), $"property {name} items");
        }
    }

    static void AssertStringEnum(JsonElement schema, string name, params string[] expected)
    {
        var property = schema.GetProperty("properties").GetProperty(name);
        var values = property.GetProperty("enum").EnumerateArray().Select(e => e.GetString()).ToArray();
        Assert.That(values, Is.EqualTo(expected), $"property {name} enum");
    }

    static void AssertMinItems(JsonElement schema, string name, int expected)
    {
        var property = schema.GetProperty("properties").GetProperty(name);
        Assert.That(property.GetProperty("minItems").GetInt32(), Is.EqualTo(expected), $"property {name} minItems");
    }

    static void AssertMinimum(JsonElement schema, string name, double expected)
    {
        var property = schema.GetProperty("properties").GetProperty(name);
        Assert.That(property.GetProperty("minimum").GetDouble(), Is.EqualTo(expected), $"property {name} minimum");
    }

    static void AssertMaximum(JsonElement schema, string name, double expected)
    {
        var property = schema.GetProperty("properties").GetProperty(name);
        Assert.That(property.GetProperty("maximum").GetDouble(), Is.EqualTo(expected), $"property {name} maximum");
    }

    static void AssertExclusiveMinimum(JsonElement schema, string name, double expected)
    {
        var property = schema.GetProperty("properties").GetProperty(name);
        Assert.That(property.GetProperty("exclusiveMinimum").GetDouble(), Is.EqualTo(expected), $"property {name} exclusiveMinimum");
    }

    static void AssertExclusiveMaximum(JsonElement schema, string name, double expected)
    {
        var property = schema.GetProperty("properties").GetProperty(name);
        Assert.That(property.GetProperty("exclusiveMaximum").GetDouble(), Is.EqualTo(expected), $"property {name} exclusiveMaximum");
    }

    static string[] RequiredParameters(JsonElement schema) =>
        schema.TryGetProperty("required", out var required) && required.ValueKind == JsonValueKind.Array
            ? required.EnumerateArray().Select(e => e.GetString()!).ToArray()
            : [];
}
