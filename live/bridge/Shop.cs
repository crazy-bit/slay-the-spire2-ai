using System.Reflection;
using Godot;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Nodes.Screens.Shops;

namespace LivePilot14;
public static partial class Pilot {
    // Use the merchant's asynchronous selection handler, including the game's
    // own payment, choice screens, discounts, and post-purchase callbacks.
    static readonly MethodInfo? SelectSlot=typeof(NMerchantSlot).GetMethod(
        "OnSelected", BindingFlags.Instance|BindingFlags.Public|BindingFlags.NonPublic,
        null, Type.EmptyTypes, null);
    static readonly HashSet<MerchantEntry> failedEntries=new();
    sealed record Pending(MerchantEntry Entry,Task Work,string Item,int Cost,int Gold,
                          int Deck,int Relics,int Potions,ulong Since);
    static Pending? pending;

    static void Purchase(NMerchantInventory inv,NMerchantSlot slot,MerchantEntry entry,Player p,int price){
        if(pending!=null || !inv.IsOpen || !ReferenceEquals(slot.Entry,entry) ||
           !slot.Hitbox.IsEnabled || !entry.IsStocked || !entry.EnoughGold ||
           entry.Cost!=price || price>p.Gold || (entry is MerchantPotionEntry && !p.HasOpenPotionSlots))return;
        string item=entry switch{
            MerchantCardEntry c=>c.CreationResult?.Card?.Id.Entry??"card",
            MerchantRelicEntry r=>r.Model?.Id.Entry??"relic",
            MerchantPotionEntry pot=>pot.Model?.Id.Entry??"potion",
            _=>"removal"
        };
        int gold=p.Gold,deck=p.Deck.Cards.Count,relics=p.Relics.Count,potions=p.Potions.Count();
        try{
            if(SelectSlot==null|| !typeof(Task).IsAssignableFrom(SelectSlot.ReturnType))
                throw new MissingMethodException("NMerchantSlot.OnSelected");
            var task=(Task)SelectSlot.Invoke(slot,null)!;
            pending=new(entry,task,item,price,gold,deck,relics,potions,Time.GetTicksMsec());
            Log($"shop start {item} price={price} gold={gold}");
        } catch(Exception ex){
            failedEntries.Add(entry);
            Log($"shop unavailable {item} {ex.GetBaseException().Message}");
        }
    }
    static bool WaitForPurchase(Node root,Player p,ulong now){
        if(pending is not {} tx)return false;
        // Removal and some relics await a card choice. Let that screen run.
        if(!tx.Work.IsCompleted){
            if(root is not NMerchantInventory)return false;
            if(now-tx.Since>30000)Stop("merchant did not finish; no duplicate purchase");
            return true;
        }
        bool changed=p.Gold!=tx.Gold || p.Deck.Cards.Count!=tx.Deck || p.Relics.Count!=tx.Relics ||
            p.Potions.Count()!=tx.Potions || !tx.Entry.IsStocked;
        if(!changed && tx.Work.IsCompletedSuccessfully && now-tx.Since<1800)return root is NMerchantInventory;
        bool ok=tx.Work.IsCompletedSuccessfully && changed;
        if(!ok)failedEntries.Add(tx.Entry);
        Log($"shop {(ok?"confirmed":"failed")} {tx.Item} price={tx.Cost} gold={tx.Gold}->{p.Gold} deck={tx.Deck}->{p.Deck.Cards.Count} relics={tx.Relics}->{p.Relics.Count} potions={tx.Potions}->{p.Potions.Count()} {tx.Work.Exception?.GetBaseException().Message}");
        pending=null;
        last="";
        next=now+300;
        return true;
    }
}
