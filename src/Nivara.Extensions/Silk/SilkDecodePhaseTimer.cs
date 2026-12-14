using System.Diagnostics;

namespace Nivara.Silk;

internal sealed class SilkDecodePhaseTimer(SilkRuntime runtime, Stopwatch sw)
{
    public double AttentionMs { get; private set; }
    public double OProjMs { get; private set; }
    public double UnsplitMs { get; private set; }

    public void MarkAttention()
    {
        runtime.Finish();
        AttentionMs += sw.Elapsed.TotalMilliseconds;
        sw.Restart();
    }

    public void MarkOProj()
    {
        runtime.Finish();
        OProjMs += sw.Elapsed.TotalMilliseconds;
        sw.Restart();
    }

    public void MarkUnsplit()
    {
        runtime.Finish();
        UnsplitMs += sw.Elapsed.TotalMilliseconds;
        sw.Restart();
    }
}
