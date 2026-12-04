namespace Nivara.Samples.Chat.Helpers;

internal static class SampleRepoPaths
{
    public static string GetRepoRoot()
        => Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", ".."));
}
