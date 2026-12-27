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

    internal static bool ReportCosineNoneLabel(VdmChoiceContext context, string optionId)
    {
        if (!VdmChoicePolicy.IsNone(optionId))
            return false;

        context.ReportNotApplicable(VdmDecisionMetadata.FallbackReasonNoneLabel);
        return true;
    }
}
