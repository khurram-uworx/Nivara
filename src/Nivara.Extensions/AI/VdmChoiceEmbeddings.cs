using Microsoft.Extensions.AI;

namespace Nivara.AI;

static class VdmChoiceEmbeddings
{
    internal readonly record struct Embedded(ReadOnlyMemory<float> Question, ReadOnlyMemory<float>[] Options);

    internal static async ValueTask<Embedded?> TryEmbedAsync(VdmChoiceContext context, CancellationToken cancellationToken)
    {
        var slot = VdmDecisionMapping.ClassifyInstructions(context.Question);
        if (slot.Other is null && (string.IsNullOrWhiteSpace(slot.Text) || context.Options.Count == 0))
        {
            if (string.IsNullOrWhiteSpace(slot.Text))
                context.ReportNotApplicable(VdmDecisionMetadata.FallbackReasonMissingQuestion);
            return null;
        }

        if (context.Options.Count == 0)
            return null;

        var optionTexts = new string?[context.Options.Count];
        var optionContents = new AIContent?[context.Options.Count];
        bool anyContent = slot.Other is not null;
        for (int i = 0; i < context.Options.Count; i++)
        {
            var option = context.Options[i];
            if (VdmHeadApplicability.ReportCosineNoneLabel(context, option.Id))
                return null;

            if (option.Contents.Count == 1 && option.Contents[0] is AIContent item && item is not TextContent)
            {
                optionContents[i] = item;
                anyContent = true;
                continue;
            }

            optionTexts[i] = string.IsNullOrWhiteSpace(option.Description) ? option.Id : option.Description;
        }

        if (!anyContent)
        {
            var texts = new string[context.Options.Count + 1];
            for (int i = 0; i < context.Options.Count; i++)
                texts[i] = optionTexts[i]!;
            texts[^1] = slot.Text!;
            IReadOnlyList<ReadOnlyMemory<float>> vectors = await context.EmbedTextsAsync(texts, cancellationToken).ConfigureAwait(false);
            var options = new ReadOnlyMemory<float>[context.Options.Count];
            for (int i = 0; i < options.Length; i++)
                options[i] = vectors[i];
            return new Embedded(vectors[^1], options);
        }

        var textValues = new List<string>();
        if (slot.Other is null)
            textValues.Add(slot.Text!);
        for (int i = 0; i < context.Options.Count; i++)
        {
            if (optionContents[i] is not null)
                continue;
            textValues.Add(optionTexts[i]!);
        }

        IReadOnlyList<ReadOnlyMemory<float>> textVectors = textValues.Count == 0
            ? []
            : await context.EmbedTextsAsync(textValues, cancellationToken).ConfigureAwait(false);

        int textCursor = 0;
        ReadOnlyMemory<float> question = slot.Other is null
            ? textVectors[textCursor++]
            : await context.EmbedContentAsync(slot.Other, cancellationToken).ConfigureAwait(false);

        var optionVectors = new ReadOnlyMemory<float>[context.Options.Count];
        int textOptionCursor = 0;
        for (int i = 0; i < optionVectors.Length; i++)
        {
            if (optionContents[i] is AIContent content)
            {
                optionVectors[i] = await context.EmbedContentAsync(content, cancellationToken).ConfigureAwait(false);
                continue;
            }

            optionVectors[i] = textVectors[textCursor + textOptionCursor];
            textOptionCursor++;
        }

        return new Embedded(question, optionVectors);
    }
}
