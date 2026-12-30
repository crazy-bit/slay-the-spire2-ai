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
public static partial class Pilot {
    static D? Read(RunState r,Player p,Node root,string screen){
        var mgr=RunManager.Instance;
        var h=p.Creature;var pcs=p.PlayerCombatState;
        var cm=CombatManager.Instance;
        var battle=cm?.IsInProgress==true?cm.DebugOnlyGetState():null;
        var ui=NCombatRoom.Instance?.Ui;
        bool hand=screen=="NCombatRoom" && ui?.Hand?.IsInCardSelection==true;
        var deck=p.Deck.Cards.Select(c=>Card(c)).ToArray();
        object Powers(Creature v)=>v.Powers.Select(q=>new{id=q.Id.Entry,amount=q.Amount}).ToArray();
        var s=new D{
            {"decision","nav"},{"context",new{act=r.CurrentActIndex+1,floor=r.ActFloor,total=r.TotalFloor,room_type=r.CurrentRoom?.RoomType.ToString(),boss=new{id=r.Act.BossEncounter?.Id.Entry}}},
            {"player",new{hp=h.CurrentHp,max_hp=h.MaxHp,gold=p.Gold,block=h.Block,deck_size=deck.Length,deck,
              powers=Powers(h),max_potions=p.MaxPotionCount,relics=p.Relics.Select(v=>new{id=v.Id.Entry}),
              potions=p.Potions.Select(v=>new{id=v.Id.Entry,index=p.GetPotionSlotIndex(v)})}}
        };
        if(screen=="NCombatRoom"&&!hand&&battle!=null){
            if(cm==null || pcs==null || ui?.Hand==null || battle.CurrentSide!=CombatSide.Player ||
                pcs.Phase!=PlayerTurnPhase.Play || cm.IsStarting || cm.PlayerActionsDisabled || cm.IsOverOrEnding ||
                cm.EndingPlayerTurnPhaseOne || cm.EndingPlayerTurnPhaseTwo || cm.IsPaused ||
                cm.IsPlayerReadyToEndTurn(p) || cm.IsExecutingCardOrPotionEffect(p) ||
                mgr.ActionExecutor?.IsRunning!=false || mgr.ActionQueueSet?.IsEmpty!=true ||
                ui.Hand.InCardPlay || ui.EndTurnButton?.IsEnabled!=true || !ui.EndTurnButton.IsVisibleInTree() ||
                pcs.PlayPile.Cards.Count!=0 || !battle.Enemies.Any(e=>e.IsHittable && e.IsAlive))return null;
            s["decision"]="combat_play";s["energy"]=pcs.Energy;s["round"]=battle.RoundNumber;
            var enemies=battle.Enemies.ToArray();
            s["enemies"]=enemies.Select(e=>new{id=e.Monster?.Id.Entry,hp=e.CurrentHp,max_hp=e.MaxHp,block=e.Block,is_targetable=e.IsHittable,powers=Powers(e),
                intents=e.Monster?.NextMove?.Intents.Select(v=>new{type=v.IntentType.ToString(),total_damage=v is AttackIntent a?a.GetTotalDamage(new[]{h},e):0}).ToArray()});
            var cards=new List<D>();s["hand"]=cards;
            foreach(var c in pcs.Hand.Cards){
                int card_index=cards.Count;var card=Card(c,enemies);cards.Add(card);
                bool can=c.CanPlay();card["can_play"]=can;if(!can)continue;
                if(c.TargetType==TargetType.AnyEnemy){
                    for(int i=0;i<enemies.Length;i++){
                        var t=enemies[i];if(t.IsAlive&&t.IsHittable&&c.CanPlayTargeting(t))
                            Add("play_card",new{card_index,target_index=i},()=>c.TryManualPlay(t));
                    }
                }else Add("play_card",new{card_index},()=>c.TryManualPlay(null));
            }
            if(p.CanUseOrRemovePotions)foreach(var v in p.Potions){
                if(v.IsQueued||v.Usage.ToString() is "Automatic" or "None"||!v.PassesCustomUsabilityCheck)continue;
                int potion_index=p.GetPotionSlotIndex(v);
                if(v.TargetType==TargetType.AnyEnemy){
                    for(int i=0;i<enemies.Length;i++){
                        var t=enemies[i];if(t.IsAlive&&t.IsHittable&&v.IsValidTarget(t))
                            Add("use_potion",new{potion_index,target_index=i},()=>v.EnqueueManualUse(t));
                    }
                }else Add("use_potion",new{potion_index},()=>v.EnqueueManualUse(v.TargetType==TargetType.Self?h:null));
            }
            Add("end_turn",new{},()=>PlayerCmd.EndTurn(p,canBackOut:false));return s;
        }
        var buttons=Buttons(root);s["ui"]=buttons.Select(Desc).ToArray();
        var map=NMapScreen.Instance;
        if(root is NMapScreen && map!=null&&map.IsTravelEnabled&&!map.IsTraveling){
            s["decision"]="map_select";
            object Pos(MapPoint v)=>new{col=v.coord.col,row=v.coord.row,type=v.PointType.ToString()};
            var points=new List<object>();s["choices"]=points;
            s["rows"]=new[]{r.Map.GetAllMapPoints().Select(v=>new{col=v.coord.col,row=v.coord.row,type=v.PointType.ToString(),children=v.Children.Select(Pos)})};
            foreach(var n in Walk(root).OfType<NMapPoint>().Where(x=>x.State.ToString()=="Travelable")){
                var v=n.Point;points.Add(Pos(v));Add("select_map_node",new{col=v.coord.col,row=v.coord.row},()=>map.OnMapPointSelectedLocally(n));
            }
            return s;
        }
        if(screen=="NMapRoom"&&map!=null&&map.IsTravelEnabled&&!map.IsOpen)Add("open_map",new{},()=>map.Open());
        if(screen=="NMerchantRoom" && root is NMerchantRoom shop)Add("open_shop",new{},()=>shop.OpenInventory());
        if(root is NMerchantInventory inv){
            var cc=new List<D>();var rr=new List<object>();var pp=new List<object>();
            s["decision"]="shop";s["cards"]=cc;s["relics"]=rr;s["potions"]=pp;
            foreach(var slot in inv.GetAllSlots()){
                if(slot.Entry is not {IsStocked:true,EnoughGold:true} ent || slot.Hitbox?.IsEnabled!=true ||
                    !slot.IsVisibleInTree() || failedEntries.Contains(ent) || ent.Cost>p.Gold)continue;
                int cost=ent.Cost;
                void Buy()=>Purchase(inv,slot,ent,p,cost);
                if(ent is MerchantCardEntry mc&&mc.CreationResult?.Card is {} c){
                    var v=Card(c);v["card_cost"]=v["cost"];v["cost"]=cost;
                    v["on_sale"]=mc.IsOnSale;
                    Add("buy_card",new{card_index=cc.Count},Buy);cc.Add(v);
                }else if(ent is MerchantRelicEntry re && re.Model is {} relic){
                    Add("buy_relic",new{relic_index=rr.Count},Buy);rr.Add(new{id=relic.Id.Entry,cost});
                }else if(ent is MerchantPotionEntry pe&&p.HasOpenPotionSlots && pe.Model is {} potion){
                    Add("buy_potion",new{potion_index=pp.Count},Buy);pp.Add(new{id=potion.Id.Entry,cost});
                }else if(ent.GetType().Name.Contains("Removal")){s["card_removal_cost"]=cost;Add("remove_card",new{},Buy);}
            }
            var back=buttons.FirstOrDefault(b=>Desc(b).Contains("BackButton"));
            if(back!=null)Add("leave_room",new{},back.ForceClick);
            return s;
        }
        var opts=new List<object>();
        foreach(var b in buttons){
            if(b is NEventOptionButton ev&&ev.Option is {} e&&!e.IsLocked){
                s["decision"]="event_choice";s["options"]=opts;
                Add("choose_option",new{option_index=opts.Count},b.ForceClick);
                opts.Add(new{index=opts.Count,id=e.Relic?.Id.Entry??e.TextKey,text_key=e.TextKey,is_proceed=e.IsProceed});
            }else if(b is NRestSiteButton rb&&rb.Option is {} o&&o.IsEnabled){
                s["decision"]="rest_site";s["options"]=opts;
                Add("choose_option",new{option_index=opts.Count},b.ForceClick);
                opts.Add(new{index=opts.Count,option_id=o.OptionId});
            }else if(b is NRewardButton reward&&reward.Reward is {} rew)
                Add("reward",new{kind=rew.GetType().Name},b.ForceClick);
        }
        if(calls.Count>0&&screen!="NMerchantRoom"&&screen!="NRewardsScreen")return s;
        var confirm=buttons.FirstOrDefault(b=>Desc(b).Contains("Confirm")||Desc(b).Contains("AcceptButton"));
        if(confirm!=null)Add("confirm",new{button=Desc(confirm)},confirm.ForceClick);
        bool rewardCard=screen=="NCardRewardSelectionScreen";
        if((hand||screen.Contains("Card")||screen.Contains("Deck")||screen.Contains("Select")) && confirm==null){
            var choices=new List<D>();
            foreach(var holder in Walk(hand?ui!.Hand:root).OfType<NCardHolder>()){
                if(holder.CardModel is not {} card||holder.Hitbox?.IsEnabled!=true)continue;
                var i=choices.Count;choices.Add(Card(card));
                void Press()=>holder.EmitSignal(NCardHolder.SignalName.Pressed,holder);
                if(rewardCard)Add("select_card_reward",new{card_index=i},Press);
                else Add("select_cards",new{indices=i.ToString()},Press);
            }
            if(choices.Count>0){
                s["decision"]=rewardCard?"card_reward":"card_select";s["cards"]=choices;s["min_select"]=1;s["max_select"]=1;s["prompt"]=screen;
                if(rewardCard)foreach(var b in buttons.Where(b=>Desc(b).Contains("CardRewardAlternative")))Add("skip_card_reward",new{},b.ForceClick);
                return s;
            }
        }
        foreach(var b in buttons){
            string n=Desc(b);
            if(b is NRewardButton||b==confirm)continue;
            if(n.Contains("ProceedButton")||n.Contains("DialogueHitbox")||n.Contains("ChestButton")||n.Contains("RelicHolder")||n.Contains("RelicBasicHolder")||n.Contains("FtueConfirm")||n.Contains("MerchantButton")||n.Contains("ContinueButton")||n.Contains("SkipButton")||
                screen is "NTreasureRoom" or "NChooseARelicSelection" or "NChooseABundleSelectionScreen" or "NCrystalSphereScreen" or "NEventRoom" or "NMerchantRoom" or "NRestSiteRoom" ||
                screen.Contains("Card")||screen.Contains("Deck")||screen.Contains("Select"))
                Add("nav",new{button=n},b.ForceClick);
        }
        return s;
    }
}
