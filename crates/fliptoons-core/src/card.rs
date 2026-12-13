pub const NUM_CARDS: usize = 60;
pub const SEASON1_OFFSET: usize = 0;
pub const SEASON2_OFFSET: usize = 30;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct CardId(pub u8);

impl CardId {
    pub const NONE: CardId = CardId(255);

    // Season 1 (typeArg 1..=30 -> CardId 0..=29)
    pub const CATERPILLAR: CardId = CardId(0);
    pub const SKUNK: CardId = CardId(1);
    pub const DRAGONFLY: CardId = CardId(2);
    pub const BEE: CardId = CardId(3);
    pub const SNAIL: CardId = CardId(4);
    pub const OSTRICH: CardId = CardId(5);
    pub const EAGLE: CardId = CardId(6);
    pub const DONKEY: CardId = CardId(7);
    pub const BUTTERFLY: CardId = CardId(8);
    pub const DOG: CardId = CardId(9);
    pub const GOAT: CardId = CardId(10);
    pub const SHEEP: CardId = CardId(11);
    pub const CAMEL: CardId = CardId(12);
    pub const RABBIT: CardId = CardId(13);
    pub const HORSE: CardId = CardId(14);
    pub const SNAKE: CardId = CardId(15);
    pub const ELEPHANT: CardId = CardId(16);
    pub const ROOSTER: CardId = CardId(17);
    pub const CAT: CardId = CardId(18);
    pub const ALLIGATOR: CardId = CardId(19);
    pub const LION: CardId = CardId(20);
    pub const MONKEY: CardId = CardId(21);
    pub const PIG: CardId = CardId(22);
    pub const PEACOCK: CardId = CardId(23);
    pub const TURKEY: CardId = CardId(24);
    pub const BULL: CardId = CardId(25);
    pub const TIGER: CardId = CardId(26);
    pub const DEER: CardId = CardId(27);
    pub const BEAR: CardId = CardId(28);
    pub const COW: CardId = CardId(29);

    // Season 2 (typeArg 101..=130 -> CardId 30..=59)
    pub const LADYBUG: CardId = CardId(30);
    pub const MOSQUITO: CardId = CardId(31);
    pub const GRASSHOPPER: CardId = CardId(32);
    pub const SPIDER: CardId = CardId(33);
    pub const FIREFLY: CardId = CardId(34);
    pub const SALAMANDER: CardId = CardId(35);
    pub const GROUNDHOG: CardId = CardId(36);
    pub const RAT: CardId = CardId(37);
    pub const GOLDFISH: CardId = CardId(38);
    pub const MOLE: CardId = CardId(39);
    pub const HEN: CardId = CardId(40);
    pub const STARFISH: CardId = CardId(41);
    pub const RACCOON: CardId = CardId(42);
    pub const PANTHER: CardId = CardId(43);
    pub const OPOSSUM: CardId = CardId(44);
    pub const MONGOOSE: CardId = CardId(45);
    pub const CAPYBARA: CardId = CardId(46);
    pub const CROW: CardId = CardId(47);
    pub const COYOTE: CardId = CardId(48);
    pub const CLOWNFISH: CardId = CardId(49);
    pub const FOX: CardId = CardId(50);
    pub const CRAB: CardId = CardId(51);
    pub const SWORDFISH: CardId = CardId(52);
    pub const GORILLA: CardId = CardId(53);
    pub const VULTURE: CardId = CardId(54);
    pub const ZEBRA: CardId = CardId(55);
    pub const SHARK: CardId = CardId(56);
    pub const RHINOCEROS: CardId = CardId(57);
    pub const HIPPOPOTAMUS: CardId = CardId(58);
    pub const SLOTH: CardId = CardId(59);

    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    #[inline]
    pub const fn is_valid(self) -> bool {
        (self.0 as usize) < NUM_CARDS
    }

    #[inline]
    pub const fn from_type_arg(type_arg: u16) -> Option<CardId> {
        if type_arg >= 1 && type_arg <= 30 {
            Some(CardId((type_arg - 1) as u8))
        } else if type_arg >= 101 && type_arg <= 130 {
            Some(CardId((type_arg - 101 + 30) as u8))
        } else {
            None
        }
    }

    #[inline]
    pub const fn type_arg(self) -> u16 {
        if self.0 < 30 {
            (self.0 as u16) + 1
        } else {
            (self.0 as u16) - 30 + 101
        }
    }

    pub fn from_name(name: &str) -> Option<CardId> {
        let upper = name.trim();
        for i in 0..NUM_CARDS {
            let def = &DEFAULT_CARDS[i];
            if def.name.eq_ignore_ascii_case(upper) {
                return Some(def.id);
            }
        }
        None
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(transparent)]
pub struct CardTags(pub u8);

impl CardTags {
    pub const NONE: CardTags = CardTags(0);
    pub const CANNOT_BE_FLIPPED: CardTags = CardTags(1 << 0);
    pub const CANNOT_BE_DISMISSED: CardTags = CardTags(1 << 1);
    pub const CANNOT_BE_RETURNED: CardTags = CardTags(1 << 2);
    pub const FISH: CardTags = CardTags(1 << 3);

    #[inline]
    pub const fn union(self, other: CardTags) -> CardTags {
        CardTags(self.0 | other.0)
    }

    #[inline]
    pub const fn contains(self, flag: CardTags) -> bool {
        (self.0 & flag.0) == flag.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Season {
    Season1,
    Season2,
    Combined,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum StarterMode {
    /// Season1 -> all S1 starters; Season2 -> all S2 starters; Combined -> all S2 starters.
    #[default]
    Default,
    /// All players receive Season 1 starter deck: [CATERPILLAR x2, SKUNK, DRAGONFLY, BEE, SNAIL].
    Season1,
    /// All players receive Season 2 starter deck: [LADYBUG, MOSQUITO x2, GRASSHOPPER, SPIDER, FIREFLY].
    Season2,
    /// Each player independently receives either the full 6-card S1 deck or full 6-card S2 deck (50/50).
    /// Never mixes S1 and S2 starter cards within a single player's 6-card deck.
    RandomPerPlayer,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnFlipKind {
    None,
    StackOnPrevious,
    StackNextOnSelf,
    FlipNextPlaced,
    FlipPreviousPlaced,
    FlipPreviousAndStackOnIt,
    FlipPreviousAndNext,
    StackAboveIfLowerRow,
    MoveSelfAboveIfUpperRow,
    PlaceNextAboveIfUpperRow,
    ReturnNextIfRankLte(u8),
    ReturnSelfIfMiddleColumn,
    ReturnPreviousAndTakeSpace,
    ReturnLowestRankAndTakeSpace,
    StackOnFirstRabbitOrFaceDown,
    DismissBottomDeckAddTopToon,
    DismissTopDeckStackTopToon,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CheckFameKind {
    None,
    PerUniqueAdjacent(i8),
    IfInLowerRow(i8),
    IfInUpperRow(Option<i8>),
    IfInMiddleCol(i8),
    IfDogInMarketOrOtherGrid(i8),
    IfMostCamels(i8),
    PerRankLte { max_rank: u8, fame: i8 },
    PerRankGte { min_rank: u8, fame: i8 },
    PerStarterInDismissed(Option<i8>),
    PerCardInDismissed(i8),
    PerIdenticalPairInDismissed(i8),
    IfAllAdjacentRankLte { max_rank: u8, bonus: Option<i8> },
    IfAnyFaceDownInGrid(Option<i8>),
    IfAllFaceUpUnique(Option<i8>),
    PerFaceUpInGrid(i8),
    CopyOneAdjacentCardFame,
    PerCardInColumnAbove(i8),
    PerCardInColumnBelow(i8),
    PerFishInGrid { fame: i8, include_self: bool },
    IfAdjacentToFish(i8),
    IfHenOrRoosterInMarketOrAnyGrid(i8),
    IfDeckRemainingGte { min_cards: u8, bonus: i8 },
    PerAdjacentOddRank(i8),
    PerCardRemainingInDeck(i8),
    IfGridCardCountGte { min_cards: u8, bonus: i8 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AfterCheckFameKind {
    None,
    LeastFameDismiss,
    LeastFameGain(i8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnHireKind {
    None,
    DismissCaterpillarInGrid,
    DiscardAnyMarketAndRefill,
    PlaceInAnyDeck,
    GainFameAndBonusAction { bonus_fame: Option<i8>, bonus_actions: u8 },
    HireAnyDismissedFree,
    DismissFaceUpInGridFree,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnDismissKind {
    None,
    PlaceInAnyDeck,
    HireFromMarketAndRefillFree,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AfterMarketKind {
    None,
    DismissSelfIfLowerRow,
    DismissAdjacentRight,
    DismissSelfIfFirstOrLastSlot,
    DismissLowestRankInGrid,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarketCostKind {
    None,
    SelfDismissCost(i16),
    AdjacentDismissCost(i16),
    SameStackDismissDiscount(i16),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CardDef {
    pub id: CardId,
    pub type_arg: u16,
    pub name: &'static str,
    pub season: u8,
    pub is_starter: bool,
    pub rank: u8,
    pub card_count: Option<u8>,
    pub base_fame: Option<i8>,
    pub tags: CardTags,
    pub on_flip: OnFlipKind,
    pub check_fame: CheckFameKind,
    pub after_check_fame: AfterCheckFameKind,
    pub on_hire: OnHireKind,
    pub on_dismiss: OnDismissKind,
    pub after_market: AfterMarketKind,
    pub market_cost: MarketCostKind,
    pub verified: bool,
}

impl CardDef {
    #[inline]
    pub const fn effective_base_fame(&self) -> i16 {
        match self.base_fame {
            Some(v) => v as i16,
            None => 0,
        }
    }

    #[inline]
    pub const fn cannot_be_flipped(&self) -> bool {
        self.tags.contains(CardTags::CANNOT_BE_FLIPPED)
    }

    #[inline]
    pub const fn cannot_be_dismissed(&self) -> bool {
        self.tags.contains(CardTags::CANNOT_BE_DISMISSED)
    }

    #[inline]
    pub const fn cannot_be_returned(&self) -> bool {
        self.tags.contains(CardTags::CANNOT_BE_RETURNED)
    }

    #[inline]
    pub const fn is_fish(&self) -> bool {
        self.tags.contains(CardTags::FISH)
    }
}

const fn def(
    id: CardId,
    name: &'static str,
    season: u8,
    is_starter: bool,
    rank: u8,
    card_count: Option<u8>,
    base_fame: Option<i8>,
    tags: CardTags,
    on_flip: OnFlipKind,
    check_fame: CheckFameKind,
    after_check_fame: AfterCheckFameKind,
    on_hire: OnHireKind,
    on_dismiss: OnDismissKind,
    after_market: AfterMarketKind,
    market_cost: MarketCostKind,
    verified: bool,
) -> CardDef {
    CardDef {
        id,
        type_arg: id.type_arg(),
        name,
        season,
        is_starter,
        rank,
        card_count,
        base_fame,
        tags,
        on_flip,
        check_fame,
        after_check_fame,
        on_hire,
        on_dismiss,
        after_market,
        market_cost,
        verified,
    }
}

pub const DEFAULT_CARDS: [CardDef; NUM_CARDS] = [
    // ================= Season 1 (0..30, typeArg 1..30) =================
    def(CardId::CATERPILLAR, "CATERPILLAR", 1, true, 0, Some(2), Some(0), CardTags::NONE,
        OnFlipKind::None, CheckFameKind::None, AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::SelfDismissCost(3), true),
    def(CardId::SKUNK, "SKUNK", 1, true, 0, Some(1), Some(0), CardTags::NONE,
        OnFlipKind::None, CheckFameKind::None, AfterCheckFameKind::LeastFameDismiss,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::DRAGONFLY, "DRAGONFLY", 1, true, 0, Some(1), Some(0), CardTags::NONE,
        OnFlipKind::None, CheckFameKind::PerUniqueAdjacent(1), AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::BEE, "BEE", 1, true, 0, Some(1), Some(1), CardTags::NONE,
        OnFlipKind::None, CheckFameKind::None, AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::SNAIL, "SNAIL", 1, true, 0, Some(1), Some(2), CardTags::NONE,
        OnFlipKind::None, CheckFameKind::None, AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::OSTRICH, "OSTRICH", 1, false, 1, Some(3), Some(1), CardTags::NONE,
        OnFlipKind::StackNextOnSelf, CheckFameKind::None, AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::EAGLE, "EAGLE", 1, false, 2, Some(2), Some(4), CardTags::CANNOT_BE_FLIPPED,
        OnFlipKind::FlipNextPlaced, CheckFameKind::None, AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::DONKEY, "DONKEY", 1, false, 3, Some(2), Some(1), CardTags::NONE,
        OnFlipKind::None, CheckFameKind::IfInLowerRow(5), AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::DismissSelfIfLowerRow,
        MarketCostKind::None, true),
    def(CardId::BUTTERFLY, "BUTTERFLY", 1, false, 4, Some(3), Some(2), CardTags::NONE,
        OnFlipKind::None, CheckFameKind::None, AfterCheckFameKind::None,
        OnHireKind::DismissCaterpillarInGrid, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::DOG, "DOG", 1, false, 5, Some(4), Some(0), CardTags::NONE,
        OnFlipKind::None, CheckFameKind::IfDogInMarketOrOtherGrid(5), AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::GOAT, "GOAT", 1, false, 6, Some(2), Some(1), CardTags::NONE,
        OnFlipKind::None, CheckFameKind::IfInUpperRow(Some(3)), AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::SHEEP, "SHEEP", 1, false, 7, Some(2), Some(1), CardTags::NONE,
        OnFlipKind::None, CheckFameKind::IfInMiddleCol(4), AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::CAMEL, "CAMEL", 1, false, 8, Some(5), Some(2), CardTags::NONE,
        OnFlipKind::None, CheckFameKind::IfMostCamels(2), AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::RABBIT, "RABBIT", 1, false, 9, Some(4), Some(3), CardTags::CANNOT_BE_FLIPPED,
        OnFlipKind::StackOnFirstRabbitOrFaceDown, CheckFameKind::None, AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::HORSE, "HORSE", 1, false, 10, Some(2), Some(4), CardTags::NONE,
        OnFlipKind::None, CheckFameKind::None, AfterCheckFameKind::None,
        OnHireKind::DiscardAnyMarketAndRefill, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::SNAKE, "SNAKE", 1, false, 11, Some(2), Some(1), CardTags::NONE,
        OnFlipKind::DismissTopDeckStackTopToon, CheckFameKind::None, AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::ELEPHANT, "ELEPHANT", 1, false, 12, Some(2), Some(7), CardTags::CANNOT_BE_FLIPPED,
        OnFlipKind::FlipPreviousPlaced, CheckFameKind::None, AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::ROOSTER, "ROOSTER", 1, false, 13, Some(2), Some(0), CardTags::NONE,
        OnFlipKind::None, CheckFameKind::PerRankLte { max_rank: 13, fame: 1 }, AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::CAT, "CAT", 1, false, 14, Some(2), Some(1), CardTags::CANNOT_BE_DISMISSED,
        OnFlipKind::None, CheckFameKind::PerStarterInDismissed(Some(1)), AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::ALLIGATOR, "ALLIGATOR", 1, false, 15, Some(2), Some(6), CardTags::NONE,
        OnFlipKind::None, CheckFameKind::None, AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::DismissAdjacentRight,
        MarketCostKind::None, true),
    def(CardId::LION, "LION", 1, false, 16, Some(2), Some(3), CardTags::NONE,
        OnFlipKind::None, CheckFameKind::IfAllAdjacentRankLte { max_rank: 16, bonus: Some(4) }, AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::MONKEY, "MONKEY", 1, false, 17, Some(2), Some(3), CardTags::NONE,
        OnFlipKind::MoveSelfAboveIfUpperRow, CheckFameKind::None, AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::PIG, "PIG", 1, false, 18, Some(1), Some(-1), CardTags::NONE,
        OnFlipKind::None, CheckFameKind::None, AfterCheckFameKind::None,
        OnHireKind::PlaceInAnyDeck, OnDismissKind::PlaceInAnyDeck, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::PEACOCK, "PEACOCK", 1, false, 19, Some(2), Some(5), CardTags::NONE,
        OnFlipKind::None, CheckFameKind::None, AfterCheckFameKind::None,
        OnHireKind::GainFameAndBonusAction { bonus_fame: Some(2), bonus_actions: 1 }, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::TURKEY, "TURKEY", 1, false, 20, Some(2), Some(5), CardTags::NONE,
        OnFlipKind::StackOnPrevious, CheckFameKind::None, AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::BULL, "BULL", 1, false, 21, Some(1), Some(3), CardTags::CANNOT_BE_FLIPPED,
        OnFlipKind::None, CheckFameKind::IfAnyFaceDownInGrid(Some(7)), AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::TIGER, "TIGER", 1, false, 22, Some(1), Some(3), CardTags::CANNOT_BE_DISMISSED,
        OnFlipKind::None, CheckFameKind::PerCardInDismissed(1), AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::DEER, "DEER", 1, false, 23, Some(1), Some(3), CardTags::NONE,
        OnFlipKind::None, CheckFameKind::IfAllFaceUpUnique(Some(5)), AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::BEAR, "BEAR", 1, false, 24, Some(1), Some(1), CardTags::NONE,
        OnFlipKind::None, CheckFameKind::PerFaceUpInGrid(1), AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::COW, "COW", 1, false, 25, Some(1), Some(0), CardTags::NONE,
        OnFlipKind::None, CheckFameKind::CopyOneAdjacentCardFame, AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),

    // ================= Season 2 (30..60, typeArg 101..130) =================
    def(CardId::LADYBUG, "LADYBUG", 2, true, 0, Some(1), Some(1), CardTags::NONE,
        OnFlipKind::None, CheckFameKind::None, AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::AdjacentDismissCost(3), true),
    def(CardId::MOSQUITO, "MOSQUITO", 2, true, 0, Some(2), Some(0), CardTags::NONE,
        OnFlipKind::None, CheckFameKind::None, AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::GRASSHOPPER, "GRASSHOPPER", 2, true, 0, Some(1), Some(1), CardTags::NONE,
        OnFlipKind::None, CheckFameKind::PerCardInColumnAbove(1), AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::SPIDER, "SPIDER", 2, true, 0, Some(1), Some(1), CardTags::NONE,
        OnFlipKind::None, CheckFameKind::PerCardInColumnBelow(1), AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::FIREFLY, "FIREFLY", 2, true, 0, Some(1), Some(1), CardTags::NONE,
        OnFlipKind::None, CheckFameKind::None, AfterCheckFameKind::LeastFameGain(2),
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::SALAMANDER, "SALAMANDER", 2, false, 1, Some(3), Some(3), CardTags::NONE,
        OnFlipKind::ReturnNextIfRankLte(1), CheckFameKind::None, AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::GROUNDHOG, "GROUNDHOG", 2, false, 2, Some(3), Some(3), CardTags::NONE,
        OnFlipKind::None, CheckFameKind::None, AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::DismissSelfIfFirstOrLastSlot,
        MarketCostKind::None, true),
    def(CardId::RAT, "RAT", 2, false, 3, Some(4), Some(1), CardTags::NONE,
        OnFlipKind::StackOnPrevious, CheckFameKind::None, AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::SameStackDismissDiscount(1), true),
    def(CardId::GOLDFISH, "GOLDFISH", 2, false, 4, Some(5), Some(1),
        CardTags::CANNOT_BE_FLIPPED.union(CardTags::FISH),
        OnFlipKind::None, CheckFameKind::PerFishInGrid { fame: 1, include_self: true }, AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::MOLE, "MOLE", 2, false, 5, Some(2), Some(3), CardTags::NONE,
        OnFlipKind::StackAboveIfLowerRow, CheckFameKind::None, AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::HEN, "HEN", 2, false, 6, Some(3), Some(0), CardTags::NONE,
        OnFlipKind::None, CheckFameKind::PerRankGte { min_rank: 6, fame: 1 }, AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::STARFISH, "STARFISH", 2, false, 7, Some(2), Some(4),
        CardTags::CANNOT_BE_FLIPPED.union(CardTags::FISH),
        OnFlipKind::FlipPreviousAndStackOnIt, CheckFameKind::None, AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::RACCOON, "RACCOON", 2, false, 8, Some(2), Some(3), CardTags::NONE,
        OnFlipKind::None, CheckFameKind::None, AfterCheckFameKind::None,
        OnHireKind::HireAnyDismissedFree, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::PANTHER, "PANTHER", 2, false, 9, Some(2), Some(2), CardTags::NONE,
        OnFlipKind::StackOnPrevious, CheckFameKind::None, AfterCheckFameKind::None,
        OnHireKind::DismissFaceUpInGridFree, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::OPOSSUM, "OPOSSUM", 2, false, 10, Some(2), Some(2), CardTags::CANNOT_BE_DISMISSED,
        OnFlipKind::None, CheckFameKind::PerIdenticalPairInDismissed(2), AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::MONGOOSE, "MONGOOSE", 2, false, 11, Some(2), Some(2), CardTags::NONE,
        OnFlipKind::DismissBottomDeckAddTopToon, CheckFameKind::None, AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::CAPYBARA, "CAPYBARA", 2, false, 12, Some(2), Some(2), CardTags::NONE,
        OnFlipKind::None, CheckFameKind::IfDeckRemainingGte { min_cards: 3, bonus: 4 }, AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::CROW, "CROW", 2, false, 13, Some(2), Some(2), CardTags::NONE,
        OnFlipKind::None, CheckFameKind::None, AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::HireFromMarketAndRefillFree, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::COYOTE, "COYOTE", 2, false, 14, Some(2), Some(5), CardTags::CANNOT_BE_RETURNED,
        OnFlipKind::ReturnPreviousAndTakeSpace, CheckFameKind::None, AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::CLOWNFISH, "CLOWNFISH", 2, false, 15, Some(2), Some(3),
        CardTags::CANNOT_BE_FLIPPED.union(CardTags::FISH),
        OnFlipKind::None, CheckFameKind::IfAdjacentToFish(2), AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::FOX, "FOX", 2, false, 16, Some(2), Some(3), CardTags::NONE,
        OnFlipKind::None, CheckFameKind::IfHenOrRoosterInMarketOrAnyGrid(3), AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::CRAB, "CRAB", 2, false, 17, Some(2), Some(5), CardTags::NONE,
        OnFlipKind::ReturnSelfIfMiddleColumn, CheckFameKind::None, AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::SWORDFISH, "SWORDFISH", 2, false, 18, Some(2), Some(8),
        CardTags::CANNOT_BE_FLIPPED.union(CardTags::FISH),
        OnFlipKind::FlipPreviousAndNext, CheckFameKind::None, AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::GORILLA, "GORILLA", 2, false, 19, Some(2), Some(5), CardTags::NONE,
        OnFlipKind::PlaceNextAboveIfUpperRow, CheckFameKind::None, AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::VULTURE, "VULTURE", 2, false, 20, Some(1), Some(6), CardTags::NONE,
        OnFlipKind::None, CheckFameKind::None, AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::DismissLowestRankInGrid,
        MarketCostKind::None, true),
    def(CardId::ZEBRA, "ZEBRA", 2, false, 21, Some(2), Some(5), CardTags::CANNOT_BE_RETURNED,
        OnFlipKind::ReturnLowestRankAndTakeSpace, CheckFameKind::None, AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    // 127 Shark: fish is explicitly false (BGA verified); scores +1 per other fish card.
    def(CardId::SHARK, "SHARK", 2, false, 22, Some(1), Some(3), CardTags::CANNOT_BE_FLIPPED,
        OnFlipKind::None, CheckFameKind::PerFishInGrid { fame: 1, include_self: false }, AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::RHINOCEROS, "RHINOCEROS", 2, false, 23, Some(1), Some(1), CardTags::NONE,
        OnFlipKind::None, CheckFameKind::PerAdjacentOddRank(3), AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::HIPPOPOTAMUS, "HIPPOPOTAMUS", 2, false, 24, Some(1), Some(0), CardTags::NONE,
        OnFlipKind::None, CheckFameKind::PerCardRemainingInDeck(2), AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
    def(CardId::SLOTH, "SLOTH", 2, false, 25, Some(1), Some(3), CardTags::NONE,
        OnFlipKind::StackOnPrevious, CheckFameKind::IfGridCardCountGte { min_cards: 8, bonus: 5 }, AfterCheckFameKind::None,
        OnHireKind::None, OnDismissKind::None, AfterMarketKind::None,
        MarketCostKind::None, true),
];

#[derive(Clone, Debug)]
pub struct CardRegistry {
    cards: [CardDef; NUM_CARDS],
}

impl Default for CardRegistry {
    fn default() -> Self {
        Self {
            cards: DEFAULT_CARDS,
        }
    }
}

impl CardRegistry {
    pub const fn new() -> Self {
        Self {
            cards: DEFAULT_CARDS,
        }
    }

    #[inline]
    pub const fn get(&self, id: CardId) -> &CardDef {
        &self.cards[id.0 as usize]
    }

    #[inline]
    pub fn get_mut(&mut self, id: CardId) -> &mut CardDef {
        &mut self.cards[id.0 as usize]
    }

    /// Configure unobserved sentinel stats (e.g., 125 Vulture `baseFame` or Season 1 partial cards).
    pub fn set_base_fame(&mut self, id: CardId, base_fame: i8) {
        self.cards[id.0 as usize].base_fame = Some(base_fame);
    }

    pub fn set_card_count(&mut self, id: CardId, count: u8) {
        self.cards[id.0 as usize].card_count = Some(count);
    }

    pub fn set_tags(&mut self, id: CardId, tags: CardTags) {
        self.cards[id.0 as usize].tags = tags;
    }

    pub fn set_check_fame(&mut self, id: CardId, check_fame: CheckFameKind) {
        self.cards[id.0 as usize].check_fame = check_fame;
    }

    pub fn starter_deck(&self, season: Season) -> [CardId; 6] {
        match season {
            Season::Season1 => [
                CardId::CATERPILLAR,
                CardId::CATERPILLAR,
                CardId::SKUNK,
                CardId::DRAGONFLY,
                CardId::BEE,
                CardId::SNAIL,
            ],
            Season::Season2 | Season::Combined => [
                CardId::LADYBUG,
                CardId::MOSQUITO,
                CardId::MOSQUITO,
                CardId::GRASSHOPPER,
                CardId::SPIDER,
                CardId::FIREFLY,
            ],
        }
    }

    pub fn all_cards(&self) -> &[CardDef; NUM_CARDS] {
        &self.cards
    }
}
