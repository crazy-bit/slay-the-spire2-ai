using System.Text.Json;
using Godot;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.Modding;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Characters;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.MonsterMoves.Intents;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.CommonUi;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Cards.Holders;
using MegaCrit.Sts2.Core.Nodes.Events;
using MegaCrit.Sts2.Core.Nodes.RestSite;
using MegaCrit.Sts2.Core.Nodes.Rewards;
using MegaCrit.Sts2.Core.Nodes.GodotExtensions;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Nodes.Screens.Shops;
using MegaCrit.Sts2.Core.Nodes.Screens.ScreenContext;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Saves;
using D=System.Collections.Generic.Dictionary<string,object>;
namespace LivePilot14;

[ModInitializer(nameof(Init))]
public static partial class Pilot {
    static SceneTree tree=null!;
    static ulong next,ready,started,stable;
    static int seq,plays,turns;
    static string last="",status="",err="",dir="",seed="V14LIVE01",session=Guid.NewGuid().ToString("N");
    static Task<RunState>? launch;
    static string F(string f)=>Path.Combine(dir,f);
    static void Log(string s){
        string line=$"{DateTime.Now:HH:mm:ss} {s}";
        GD.Print("[LivePilot14] "+line);
        try {File.AppendAllText(F("live.log"),line+"\n");}catch{}
    }
    public static void Init(){
        string arm=Path.Combine(Path.GetDirectoryName(typeof(Pilot).Assembly.Location)!,"run.once");
        if(!File.Exists(arm))return;
        var lines=File.ReadAllLines(arm);
        if(lines.Length<2||!long.TryParse(lines[0],out var t)||t<DateTimeOffset.UtcNow.ToUnixTimeSeconds())return;
        if(lines.Length>2 && System.Text.RegularExpressions.Regex.IsMatch(lines[2],"^[A-Z0-9]{1,13}$"))seed=lines[2];
        dir=lines[1];if(!Directory.Exists(dir))return;
        File.Move(arm,arm+".used",true);
        tree=(SceneTree)Engine.GetMainLoop();started=Time.GetTicksMsec();
        tree.ProcessFrame+=Tick;Log("armed "+session);
    }
    static void Stop(string why){
        tree.ProcessFrame-=Tick;
        if(launch?.IsCompletedSuccessfully==true && RunManager.Instance?.ActionQueueSet is {} q)q.ActionEnqueued-=Recorded;
        Log($"STOP {why} cards={plays} endturn={turns}");
        File.WriteAllText(F("done.txt"),why);
    }
    static void Recorded(GameAction a){
        if(a is PlayCardAction c){plays++;Log($"play {c.CardModelId} target={c.TargetId}");}
        else if(a is ReadyToBeginEnemyTurnAction){turns++;Log("end turn");}
        else Log("action "+a.GetType().Name);
    }
    static bool hooked;
    static void Tick(){
        var now=Time.GetTicksMsec();if(now<next)return;next=now+115;
        try{
            if(File.Exists(F("STOP"))||Input.IsKeyPressed(Key.F9)||now-started>5400000){Stop("disarmed");return;}
            var game=NGame.Instance;var mgr=RunManager.Instance;
            if(game==null||mgr==null||tree.Paused||game.Transition?.InTransition==true)return;
            var modal=NModalContainer.Instance?.OpenModal;
            if(launch==null){
                if(now-started>130000){Stop("menu timeout");return;}
                if(game.MainMenu is not {} menu || !menu.IsVisibleInTree()||mgr.IsInProgress)return;
                if(modal!=null)return;
                if(ready==0){ready=now+2650;Log("menu ready");return;}
                if(now<ready)return;
                var saves=SaveManager.Instance;
                if(saves.CurrentProfileId!=1){Stop("unexpected profile");return;}
                if(saves.HasRunSave){Stop("existing save, leaving it untouched");return;}
                Log("start Ironclad A0 "+seed);
                launch=game.StartNewSingleplayerRun(ModelDb.Character<Ironclad>(),false,ActModel.GetDefaultList(),Array.Empty<ModifierModel>(),seed,GameMode.Standard,0);
                return;
            }
            if(launch.IsFaulted||launch.IsCanceled){Stop("launch error "+launch.Exception);return;}
            if(!launch.IsCompleted)return;
            var r=launch.Result;
            if(!ReferenceEquals(mgr.DebugOnlyGetState(),r)||mgr.ShouldSave||mgr.NetService?.Type!=NetGameType.Singleplayer ||
                r.Players.Count!=1||r.Players[0].Character is not Ironclad || r.AscensionLevel!=0||r.GameMode!=GameMode.Standard){
                Stop("run mismatch");return;
            }
            if(!hooked){hooked=true;mgr.ActionQueueSet.ActionEnqueued+=Recorded;Log($"verified live seed={r.Rng.StringSeed} save={mgr.ShouldSave}");}
            var p=r.Players[0];
            var root=(modal as Node)??ActiveScreenContext.Instance?.GetCurrentScreen() as Node;
            var screen=root?.GetType().Name??"-";
            string state=$"act={r.CurrentActIndex+1} floor={r.TotalFloor} room={r.CurrentRoom?.RoomType} hp={p.Creature.CurrentHp}/{p.Creature.MaxHp} gold={p.Gold} round={p.Creature.CombatState?.RoundNumber} screen={screen} cards={plays}";
            if(state!=status)Log(status=state);
            if(mgr.IsGameOver||screen=="NGameOverScreen"||p.Creature.IsDead){Stop("ended "+state);return;}
            if(root==null || (modal!=null&&!screen.Contains("Ftue")))return;
            if(WaitForPurchase(root,p,now))return;
            options.Clear();calls.Clear();
            var s=Read(r,p,root,screen);
            if(s==null){last="";return;}
            var sig=JsonSerializer.Serialize(new{screen,s,actions=options});
            if(last!=sig){
                seq++;stable=now+160;
                File.WriteAllText(F("state.tmp"),JsonSerializer.Serialize(new{session,id=seq,seed,screen,s,actions=options}));
                File.Move(F("state.tmp"),F("state.json"),true);
                last=sig;
                return;
            }
            if(now<stable||calls.Count==0||!File.Exists(F("choice.json")))return;
            using var doc=JsonDocument.Parse(File.ReadAllText(F("choice.json")));
            var a=doc.RootElement;
            if(a.GetProperty("session").GetString()!=session||a.GetProperty("id").GetInt32()!=seq)return;
            int k=a.GetProperty("index").GetInt32();if(k<0||k>=calls.Count)return;
            Log($"submit {seq} {JsonSerializer.Serialize(options[k])}");
            last="";next=now+(screen=="NCombatRoom"?335UL:680UL);
            calls[k]();
        }catch(Exception ex){if(err!=ex.ToString())Log(err=ex.ToString());next=now+850;}
    }

    static readonly List<object> options=new();
    static readonly List<System.Action> calls=new();
    static void Add(string action,object args,System.Action fn){options.Add(new{action,args});calls.Add(fn);}
    static IEnumerable<Node> Walk(Node n){
        if(n.IsQueuedForDeletion()||n is CanvasItem a&&!a.IsVisibleInTree())yield break;
        yield return n;
        foreach(var c in n.GetChildren())foreach(var z in Walk(c))yield return z;
    }
    static List<NClickableControl> Buttons(Node root)=>Walk(root).OfType<NClickableControl>().Where(b=>b.IsEnabled).ToList();
    static string Desc(Node b)=>b.GetType().Name+"/"+b.Name;
    static D Card(CardModel c,Creature[]? targets=null){
        var stats=c.DynamicVars.Values.ToDictionary(v=>v.Name.ToLowerInvariant(),v=>(int)v.BaseValue);
        var hits=new List<object>();
        if(targets!=null){
            try{
                c.UpdateDynamicVarPreview(CardPreviewMode.Normal,null,c.DynamicVars);
                foreach(var v in c.DynamicVars.Values)stats[v.Name.ToLowerInvariant()]=(int)v.PreviewValue;
                if(c.Type==CardType.Attack)for(int i=0;i<targets.Length;i++){
                    if(!targets[i].IsHittable)continue;
                    c.DynamicVars.ClearPreview();
                    c.UpdateDynamicVarPreview(CardPreviewMode.Normal,targets[i],c.DynamicVars);
                    var v=c.DynamicVars.Values.FirstOrDefault(x=>x.Name.Equals("Damage",StringComparison.OrdinalIgnoreCase));
                    if(v!=null)hits.Add(new{target_index=i,damage=(int)v.PreviewValue,total_damage=(int)v.PreviewValue*Math.Max(1,stats.GetValueOrDefault("repeat"))});
                }
            }catch{}finally{c.DynamicVars.ClearPreview();}
        }
        return new D{{"id",c.Id.Entry},{"type",c.Type.ToString()},{"cost",c.EnergyCost.GetResolved()},{"rarity",c.Rarity.ToString()},{"upgraded",c.IsUpgraded},{"target_type",c.TargetType.ToString()},{"stats",stats},{"damage_by_target",hits}};
    }
}
