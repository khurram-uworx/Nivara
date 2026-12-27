namespace Nivara.AI;

static class VdmHeadApplicability
{
    internal static bool ReportLinearMismatch(VdmChoiceContext context, IReadOnlyList<string> fixedOptions)
    {
        for (int i = 0; i < context.Options.Count; i++)
        {
            if (!fixedOptions.Contains(context.Options[i].Id, StringComparer.Ordinal))
            {
                context.ReportNotApplicable(VdmDecisionMetadata.FallbackReasonOptionsMismatch);
                return true;
            }
        }

        return false;
    }

    internal static bool TryGetCosineQuestion(VdmChoiceContext context, out string questionText)
    {
        string? text = VdmDecisionMapping.ContentsToText(context.Question.Instructions);
        if (string.IsNullOrWhiteSpace(text) || context.Options.Count == 0)
        {
            if (string.IsNullOrWhiteSpace(text))
                context.ReportNotApplicable(VdmDecisionMetadata.FallbackReasonMissingQuestion);
            questionText = string.Empty;
            return false;
        }

        questionText = text;
        return true;
    }

    internal static bool ReportCosineNoneLabel(VdmChoiceContext context, string optionId)
    {
        if (!VdmChoicePolicy.IsNone(optionId))
            return false;

        context.ReportNotApplicable(VdmDecisionMetadata.FallbackReasonNoneLabel);
        return true;
    }
}
