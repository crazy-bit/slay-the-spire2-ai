using System.Reflection;
using System.Reflection.Emit;
using System.Runtime.CompilerServices;
using HarmonyLib;
using MegaCrit.Sts2.Core.Audio.Debug;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Models.Events;
using MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent;
using MegaCrit.Sts2.Core.Nodes.Events.Custom.CrystalSphere;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.Vfx.Utilities;

namespace Sts2Headless;

// Adapt presentation and the Crystal Sphere click input in this private host.
internal static class HeadlessAudio
{
    public static void Install()
    {
        var harmony = new Harmony("spirelab.headless.presentation");
        harmony.Patch(AccessTools.Method(typeof(MegaCrit.Sts2.Core.Models.Monsters.SoulNexus),
            "AfterDeath", new[] {typeof(MegaCrit.Sts2.Core.Entities.Creatures.Creature)}),
            transpiler: new HarmonyMethod(typeof(HeadlessAudio), nameof(WithoutSpine)));
        foreach (var arm in new[] { typeof(MegaCrit.Sts2.Core.Models.Monsters.Crusher),
                                    typeof(MegaCrit.Sts2.Core.Models.Monsters.Rocket) })
            harmony.Patch(AccessTools.Method(arm, "BeforeDeath"),
                prefix: new HarmonyMethod(typeof(HeadlessAudio), nameof(SkipDeathPresentation)));
        harmony.Patch(AccessTools.Method(typeof(Trial), "Accept"),
            transpiler: new HarmonyMethod(typeof(HeadlessAudio), nameof(WithoutPortrait)));
        harmony.Patch(AccessTools.Method(typeof(Trial), "AddVfxAnchoredToPortrait"),
            prefix: new HarmonyMethod(typeof(HeadlessAudio), nameof(SkipPortraitFx)));
        harmony.Patch(AccessTools.Method(typeof(NCrystalSphereScreen), "ShowScreen"),
            prefix: new HarmonyMethod(typeof(HeadlessAudio), nameof(ClickCells)));
        foreach (var option in new[] { AccessTools.Method(typeof(JungleMazeAdventure), "SafetyInNumbers"),
                                        AccessTools.Method(typeof(DenseVegetation), "Rest"),
                                        AccessTools.Method(typeof(Amalgamator), "CombineStrikes"),
                                        AccessTools.Method(typeof(Amalgamator), "CombineDefends") })
        {
            var machine = option.GetCustomAttribute<AsyncStateMachineAttribute>()!.StateMachineType;
            harmony.Patch(AccessTools.Method(machine, "MoveNext"),
                transpiler: new HarmonyMethod(typeof(HeadlessAudio), nameof(WithoutSound)));
        }
    }

    // v0.111.1 removes its listener then plays an animation on a missing node.
    // Preserve the cleanup, skipping only the verified animation tail.
    static IEnumerable<CodeInstruction> WithoutSpine(IEnumerable<CodeInstruction> body)
    {
        var codes = body.ToList();
        var start = codes.FindIndex(x => x.operand is MethodInfo m && m.Name == "remove_Died");
        var calls = codes.Skip(start + 1).Select(x => x.operand).OfType<MethodInfo>().Select(m => m.Name);
        if (start < 0 || !calls.SequenceEqual(new[] { "get_Instance", "get_Creature",
                "GetCreatureNode", "get_SpineAnimation", "SetAnimation" }))
            throw new InvalidOperationException("Unexpected Soul Nexus animation");
        return codes.Take(start + 1).Append(new CodeInstruction(OpCodes.Ret));
    }

    // In v0.111.1 only the music, sound and background animations run in
    // these two BeforeDeath overrides. Game combat resolution remains in the engine.
    static bool SkipDeathPresentation(ref Task __result)
    {
        __result = Task.CompletedTask;
        return false;
    }

    static bool SkipPortraitFx() => false;

    static IEnumerable<CodeInstruction> WithoutPortrait(IEnumerable<CodeInstruction> body)
    {
        foreach (var op in body)
        {
            if (op.operand is MethodInfo method)
            {
                var type = method.DeclaringType?.Name;
                var replacement = (type, method.Name) switch {
                    ("NEventRoom","get_Layout") => nameof(NoLayout),
                    ("NEventLayout","RemoveNodesOnPortrait") => nameof(NoNodes),
                    ("NEventRoom","SetPortrait") => nameof(NoPortrait),
                    _ => null
                };
                if (replacement != null)
                {
                    op.opcode = OpCodes.Call;
                    op.operand = AccessTools.Method(typeof(HeadlessAudio), replacement);
                }
            }
            yield return op;
        }
    }

    static MegaCrit.Sts2.Core.Nodes.Events.NEventLayout? NoLayout(object? room) => null;
    static void NoNodes(object? layout) { }
    static void NoPortrait(object? room, object? portrait) { }

    // Fixed, observable-only input for the UI minigame. Real game code spends
    // charges, resolves each cell, grants rewards and completes the event.
    static bool ClickCells(CrystalSphereMinigame __0)
    {
        foreach (var cell in __0.cells)
        {
            if (__0.IsFinished) break;
            if (!cell.IsHidden) continue;
            var click = __0.CellClicked(cell);
            if (!click.IsCompleted)
                throw new InvalidOperationException("Crystal Sphere requires asynchronous input");
            click.GetAwaiter().GetResult();
        }
        if (!__0.IsFinished)
            throw new InvalidOperationException("Crystal Sphere ran out of visible choices");
        return false;
    }

    static IEnumerable<CodeInstruction> WithoutSound(IEnumerable<CodeInstruction> body)
    {
        foreach (var code in body)
        {
            if (code.operand is MethodInfo method && method.DeclaringType == typeof(NDebugAudioManager)
                && method.Name == "Play" && !method.IsStatic)
            {
                code.opcode = OpCodes.Call;
                code.operand = AccessTools.Method(typeof(HeadlessAudio), nameof(Silent));
            }
            else if (code.operand is MethodInfo shake && shake.DeclaringType == typeof(NGame)
                && shake.Name == "ScreenShakeTrauma")
            {
                code.opcode = OpCodes.Call;
                code.operand = AccessTools.Method(typeof(HeadlessAudio), nameof(NoShake));
            }
            else if (code.operand is MethodInfo stop && stop.DeclaringType == typeof(NDebugAudioManager)
                && stop.Name == "Stop" && code.opcode == OpCodes.Callvirt)
            {
                code.opcode = OpCodes.Call;
                code.operand = AccessTools.Method(typeof(HeadlessAudio), nameof(StopSound));
            }
            else if (code.operand is MethodInfo fx && fx.DeclaringType == typeof(NGame)
                && fx.Name == "ScreenRumble" && code.opcode == OpCodes.Callvirt)
            {
                code.opcode = OpCodes.Call;
                code.operand = AccessTools.Method(typeof(HeadlessAudio), nameof(NoRumble));
            }
            else if (code.operand is MethodInfo wait && wait.DeclaringType == typeof(Cmd)
                && wait.Name == "CustomScaledWait" && code.opcode == OpCodes.Call)
                code.operand = AccessTools.Method(typeof(HeadlessAudio), nameof(NoDelay));
            yield return code;
        }
    }

    static int Silent(NDebugAudioManager? audio, string stream, float volume, PitchVariance pitch) => 0;
    static void NoShake(NGame? game, ShakeStrength strength) { }
    static void StopSound(NDebugAudioManager? audio, int id, float fadeTime) { }
    static void NoRumble(NGame? game, ShakeStrength strength, ShakeDuration duration, RumbleStyle style) { }
    static Task NoDelay(float fast, float normal, bool ignore, CancellationToken ct) => Task.CompletedTask;
}
