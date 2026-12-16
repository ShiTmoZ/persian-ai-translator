"""Post-translation quality assurance and whole-book deterministic term mining."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from translator_core.models import GlossaryEntry
from translator_core.prompts import normalize_persian_chars

_SCRIPT_RANGES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Greek", re.compile(r"[\u0370-\u03FF\u1F00-\u1FFF]+")),
    ("Cyrillic", re.compile(r"[\u0400-\u04FF]+")),
    ("CJK", re.compile(r"[\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF]+")),
    ("Devanagari", re.compile(r"[\u0900-\u097F]+")),
    ("Thai", re.compile(r"[\u0E00-\u0E7F]+")),
    ("Hebrew", re.compile(r"[\u0590-\u05FF]+")),
)

_COMMENTARY_LEAK_RE = re.compile(
    r"(?:\*\*توضیح|\bتوضیح\s*:|\bتوضیحات\s*:|\bیادداشت\s*:|"
    r"\bترجمه\s+تحت[\s\u200c]*اللفظی\s*:|^\s*(?:Explanation|Note|Transliteration)\s*:)",
    re.IGNORECASE | re.MULTILINE,
)

_LEADING_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "a", "an", "in", "on", "at", "of", "to", "for", "with", "by", "from",
        "but", "and", "or", "when", "while", "after", "before", "if", "as", "it",
        "he", "she", "they", "we", "you", "this", "that", "there", "then", "now",
        "no", "not", "all", "yet", "so", "even", "only", "just", "still", "here",
        "what", "who", "where", "why", "how", "his", "her", "their", "our", "your",
        "its", "my", "into", "over", "under", "through", "between", "among",
        "because", "since", "until", "unless", "though", "although", "however",
        "meanwhile", "suddenly", "perhaps",
    }
)

_PROPER_NOUN_EXCLUDES: frozenset[str] = _LEADING_STOPWORDS | frozenset(
    {
        "i", "ok", "oh", "ah", "yes", "well", "sir", "madam", "mr", "mrs", "ms", "dr",
        "prof", "st", "chapter", "part", "book", "section", "figure", "table", "page",
        "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
        "january", "february", "march", "april", "may", "june", "july", "august",
        "september", "october", "november", "december",
        "english", "french", "german", "spanish", "russian", "chinese", "persian",
        "latin", "greek", "god", "lord", "heaven", "hell",
    }
)

_ROMAN_NUMERAL_RE = re.compile(
    r"^(?:M{0,3}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3}))$"
)

_NUMBER_WORDS: frozenset[str] = frozenset(
    {
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
        "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
        "sixteen", "seventeen", "eighteen", "nineteen", "twenty", "thirty",
        "forty", "fifty", "sixty", "seventy", "eighty", "ninety", "hundred",
        "thousand", "million", "first", "second", "third", "fourth", "fifth",
        "half", "quarter",
    }
)

# ~700 common everyday English prose words so generic vocabulary is filtered out
# while coined/worldbuilding/domain terms surface cleanly.
_COMMON_ENGLISH_WORDS: frozenset[str] = frozenset(
    """
    a about above across act action actual actually add address admit adopt adult
    advance advantage advice affair affect afford afraid after afternoon again
    against age agency agent ago agree ahead air almost alone along already also
    although always among amount analysis ancient and anger angle angry animal
    another answer any anybody anyone anything anyway anywhere apart apparent
    apparently appear appearance apply approach appropriate area argue argument arm
    army around arrange arrive art article artist as ask aspect assume attack
    attempt attend attention attitude attract audience author authority available
    avenue average avoid awake award aware away awful back background bad badly
    bag balance ball band bank bar bare barely base basic basically basis basket
    battle be bear beat beautiful beauty became because become bed bedroom been
    before began begin beginning behavior behind being belief believe belong below
    belt bend beneath benefit beside besides best better between beyond big bill
    billion bird birth bit black blade blame blank blind block blood blow blue
    board boat body bone book boot border born borrow boss both bother bottle
    bottom bought bound box boy brain branch brave bread break breakfast breath
    breathe bridge brief bright bring broad broke broken brother brought brown
    brush budget build building built bullet bunch burden burn burst bury bus
    business busy but butter button buy buyer by cabin cable cake call calm came
    camera camp campaign can cancel cancer candidate candle cannot cap capable
    capacity capital captain capture car card care career careful carefully carry
    case cash cast castle cat catch category caught cause cease ceiling celebrate
    cell center central century certain certainly chain chair chairman challenge
    chamber champion chance change channel chapter character characteristic charge
    charity chart chase cheap check cheek cheese chest chicken chief child
    children chimney choice choose chose chosen church circle circumstance citizen
    city civil claim class classic clean clear clearly client climate climb clock
    close closely closer closest cloth clothes clothing cloud club clue coach coal
    coast coat code coffee cold collapse collar collect collection college color
    column combination combine come comfort comfortable command comment commercial
    commission commit committee common communicate community company compare
    comparison compete competition complain complete completely complex component
    computer concentrate concept concern concert conclude condition conduct
    conference confidence confirm conflict confuse connect connection conscious
    consequence consider considerable consist constant constantly construct
    contact contain contemporary content contest context continue contract
    contrast contribute control convenient conversation convert convince cook
    cool copy core corner corporate correct cost cotton could council count
    counter country county couple courage course court cousin cover crack craft
    crash crazy cream create creation creative creature credit crew crime criminal
    crisis critic critical criticism cross crowd crucial cruel cry cultural
    culture cup curious current currently curtain curve custom customer cut cycle
    dad daily damage dance danger dangerous dare dark darkness data date daughter
    dawn day dead deal dealer dear death debate debt decade decide decision
    declare decline decrease deep deeply defeat defend defense define definitely
    definition degree delay delete deliberate delicate deliver demand democracy
    demonstrate deny department depend dependent deposit depress depth describe
    description desert deserve design designer desire desk desperate despite
    destroy destruction detail detect determine develop development device devote
    dialogue diamond diary die diet differ difference different differently
    difficult difficulty dig digital dimension dinner direct direction directly
    director dirt dirty disagree disappear disaster discipline discover discovery
    discuss discussion disease dish disk dismiss display distance distant distinct
    distribute distribution district disturb divide division do doctor document
    dog dollar domestic dominant dominate done door double doubt down dozen draft
    drag drama dramatic draw drawer dream dress drew drink drive driver drop
    drove drug dry due dull during dust duty each eager ear early earn earth ease
    easily east eastern easy eat economic economy edge edit edition editor educate
    education effect effective effectively efficiency efficient effort egg eight
    either elaborate elbow elder elect election electric electricity electronic
    element elementary eliminate else elsewhere email embrace emerge emergency
    emotion emotional emphasis emphasize employ employee employer empty enable
    encounter encourage end endless enemy energy enforce engage engine engineer
    enhance enjoy enormous enough ensure enter enterprise entertain entire
    entirely entrance entry environment equal equally equipment equivalent era
    error escape especially essay essential essentially establish estate estimate
    etc eternal even evening event eventually ever every everybody everyone
    everything everywhere evidence evident evil exact exactly exam examine
    example exceed excellent except exception exchange excite excitement exclude
    excuse execute executive exercise exhaust exhibit exist existence existing
    expand expect expectation expense expensive experience experiment expert
    explain explanation explode explore explosion expose express expression
    extend extension extensive extent external extra extraordinary extreme
    extremely eye fabric face facility fact factor factory fade fail failure faint
    fair fairly faith fall false familiar family famous fan fancy far farm farmer
    fashion fast fasten fat fate father fault favor favorite fear feature federal
    fee feed feel feeling feet fell fellow felt female fence festival fetch fever
    few fiber fiction field fierce fifteen fifth fifty fight figure file fill film
    final finally finance financial find finding fine finger finish fire firm
    first fish fit five fix flag flame flash flat flavor flee flesh flew flight
    float flood floor flow flower fly focus fold folk follow following food fool
    foot football for forbid force foreign forest forever forget forgive forgot
    forgotten form formal former formerly formula forth fortune forty forward
    fought found foundation four fourth frame framework free freedom freeze french
    frequent frequently fresh friend friendly friendship from front frost frown
    frozen fruit fuel full fully fun function fund fundamental funny fur
    furniture further furthermore future gain galaxy gallery game gang gap garage
    garden gas gate gather gave gaze gear general generally generate generation
    generous gentle gently genuine gesture get ghost giant gift girl give given
    glad glance glass glimpse global globe glory glove go goal god goes going
    gold golden gone good goodbye goods got govern government governor grab grace
    grade gradual gradually grain grand grandfather grandmother grant grass
    grateful grave gray great greatly green greet grew grief grin grind grip
    grocery ground group grow growth guarantee guard guess guest guide guideline
    guilt guilty gun guy habit had hair half hall hand handle hang happen happily
    happy harbor hard hardly harm hat hate have having he head headline
    headquarters health healthy hear heard heart heat heaven heavily heavy heel
    height held helicopter hell hello help helpful hence her here heritage hero
    herself hesitate hey hidden hide high highlight highly highway hill him
    himself hint hip hire his historian historic historical history hit hold hole
    holiday hollow holy home honest honesty honey honor hook hope horizon horror
    horse hospital host hot hotel hour house household housing how however huge
    human humor hundred hung hungry hunt hurry hurt husband ice idea ideal
    identify identity ie if ignore ill illegal illness illustrate image
    imagination imagine immediate immediately immigrant impact implement imply
    import importance important impose impossible impress impression improve
    improvement impulse in inch incident include including income incorporate
    increase increased increasingly incredible indeed independent index indicate
    individual industrial industry inevitable inevitably infant infect infection
    inflation influence inform information ingredient initial initially initiate
    initiative injure injury inner innocent input inquiry insect inside insight
    insist inspect inspire install instance instant instead instinct institute
    institution instruct instruction instrument insult insurance intellect
    intellectual intelligence intelligent intend intense intensity intent intention
    interact interaction interest interested interesting internal international
    internet interpret interval intervene interview into introduce introduction
    invade invasion invent invention invest investigate investigation investment
    investor invite involve involvement iron is island isolate issue it item its
    itself jacket jail jam january jar jaw jazz jeans jet jewel job join joint
    joke journal journalist journey joy judge judgment juice july jump june
    junior just justice justify keep kept key kick kid kill killer kind king
    kingdom kiss kitchen knee knew knife knock know knowledge known lab label
    labor laboratory lack ladder lady laid lake lamp land landscape language lap
    large largely last late lately later latest latter laugh laughter launch law
    lawn lawyer lay layer lazy lead leader leadership leading leaf league lean
    learn learning least leather leave lecture led left leg legacy legal legend
    legislation legitimate lemon length less lesson let letter level liberal
    liberty library license lid lie life lift light like likely limit limitation
    limited line link lip liquid list listen literally literary literature little
    live lively living load loan local locate location lock lodge log logic
    logical lonely long look loop loose lose loss lost lot loud love lovely lover
    low lower loyal luck lucky lunch lung luxury machine mad madam made magazine
    magic magnetic maid mail main mainly maintain maintenance major majority
    make maker makeup male mall mama man manage management manager manner
    manual manufacture manufacturer many map march margin mark market marketing
    marriage married marry mask mass massive master match mate material math
    matter mature maximum may maybe mayor me meal mean meaning meaningful means
    meanwhile measure measurement meat mechanism media medical medicine medium
    meet meeting melt member membership memory mental mention menu mere merely
    merit mess message metal meter method middle might mild mile military milk
    mill million mind mine mineral minimal minimum minister minor minority minute
    miracle mirror miss missile mission mistake mix mixture mobile mode model
    moderate modern modest modify molecule moment Monday money monitor monkey
    month mood moon moral more moreover morning mortal most mostly mother motion
    motivate motive motor mount mountain mouse mouth move movement movie much mud
    multiple murder muscle museum music musical musician must mutual my myself
    mystery myth nail naked name narrative narrow nation national native natural
    naturally nature near nearby nearly neat necessarily necessary necessity neck
    need negative neglect negotiate neighbor neighborhood neither nerve nervous
    nest net network neutral never nevertheless new newly news newspaper next
    nice night nine no nobody nod noise none nonetheless noon nor normal
    normally north northern nose not note nothing notice notion novel now
    nowhere nuclear number numerous nurse nut object objective obligation
    observation observe observer obtain obvious obviously occasion occasional
    occasionally occupation occupy occur ocean odd odds of off offend offense
    offensive offer office officer official often oh oil ok okay old olympic on
    once one ongoing onion online only onto open opening operate operation
    operator opinion opponent opportunity oppose opposite opposition option or
    orange orbit order ordinary organ organic organization organize origin
    original originally other others otherwise ought our ours ourselves out
    outcome outdoor outer outfit outlet outline output outside outstanding oven
    over overall overcome overlook overnight owe own owner ownership pace pack
    package page paid pain painful paint painter painting pair palace pale palm
    pan panel panic pant paper parade parent park parking part partial partially
    participate participation particle particular particularly partly partner
    partnership party pass passage passenger passion passive past pat patch path
    patience patient pattern pause pay payment peace peaceful peak peer pen
    penalty pencil people pepper per perceive percent percentage perception
    perfect perfectly perform performance perhaps period permanent permission
    permit person personal personality personally perspective persuade pet phase
    phenomenon philosophy phone photo photograph photographer phrase physical
    physically physician piano pick picture pie piece pig pile pill pilot pin
    pink pint pioneer pipe pitch place plain plan plane planet planning plant
    plastic plate platform play player please pleasure plenty plot plug plus
    pocket poem poet poetry point pole police policy polish polite political
    politician politics poll pollution pond pool poor pop popular population
    porch port portion portrait pose position positive possess possession
    possible possibly post pot potato potential potentially pound pour poverty
    powder power powerful practical practice praise pray prayer preach precede
    precious precise precisely predict prefer preference pregnant premise
    preparation prepare presence present presentation preserve president press
    pressure pretend pretty prevail prevent previous previously price pride
    priest primarily primary prime primitive prince princess principal principle
    print prior priority prison prisoner privacy private probably problem
    procedure proceed process produce producer product production profession
    professional professor profile profit program progress project prominent
    promise promote prompt proof proper properly property proportion proposal
    propose prospect protect protection protein protest proud prove provide
    provider province provision psychological psychologist psychology public
    publication publicly publish publisher pull pulse pump punch punish purchase
    pure purely purple purpose pursue push put qualify quality quantity quarter
    queen question quick quickly quiet quietly quit quite quote race racial
    rack radar radiation radical radio rage rail rain raise ran range rank rapid
    rapidly rare rarely rat rate rather ratio rational raw reach react reaction
    read reader readily reading ready real reality realize really rear reason
    reasonable reasonably rebel recall receive recent recently recipe recognition
    recognize recommend recommendation record recover recovery recruit red reduce
    reduction refer reference reflect reflection reform refrigerator refuse
    regard regarding regardless regime region regional register regret regular
    regularly regulate regulation reinforce reject relate relation relationship
    relative relatively relax release relevant reliable relief relieve religion
    religious rely remain remaining remark remarkable remember remind remote
    remove render repair repeat replace reply report reporter represent
    representation representative republic republican reputation request require
    requirement rescue research researcher resemble reservation reserve resident
    resist resistance resolution resolve resort resource respect respectively
    respond response responsibility responsible rest restaurant restore restrict
    restriction result resume retail retain retire retirement retreat return
    reveal revenue reverse review revolution revolutionary reward rhythm ribbon
    rice rich rid ride rider ridge rifle right rigid ring riot rip rise risk
    ritual rival river road roar roast rob rock rocket rod role roll roman
    romantic roof room root rope rose rough roughly round route routine row
    royal rub rubber rude rug ruin rule ruler rumor run runner running rural rush
    russian sacred sad sadly safe safely safety said sail saint sake salad
    salary sale sales salt same sample sanction sand sandwich sat satellite
    satisfaction satisfy Saturday sauce save saving say scale scan scandal
    scared scary scatter scenario scene schedule scheme scholar scholarship
    school science scientific scientist scope score scratch scream screen
    script sculpture sea seal search season seat second secondary secret
    secretary section sector secure security see seed seek seem seen segment
    seize select selection self sell senate senator send senior sense sensitive
    sentence separate separately sequence series serious seriously servant serve
    service session set setting settle settlement seven several severe severely
    sex sexual shade shadow shake shall shallow shame shape share sharp sharply
    she shed sheep sheer sheet shelf shell shelter shift shine ship shirt shock
    shoe shook shoot shooting shop shopping shore short shortly shot should
    shoulder shout shove show shower shown shrink shrug shut shuttle shy sick
    side sigh sight sign signal signature significance significant significantly
    silence silent silk silly silver similar similarly simple simply sin since
    sing singer single sink sir sister sit site situation six size ski skill
    skilled skin skip skirt sky slam slap slave sleep sleeve slice slide slight
    slightly slip slope slow slowly small smart smell smile smoke smooth snap
    snow so soak soap soccer social society sock soft softly software soil solar
    sold soldier sole solely solid solution solve some somebody somehow someone
    something sometimes somewhat somewhere son song soon sophisticated sorry
    sort soul sound soup source south southern space spanish spare spark speak
    speaker special specialist species specific specifically specify spectacle
    speech speed spell spend spent sphere spill spin spirit spiritual spite
    split spoke spoken sponsor spoon sport spot spouse spread spring spy square
    squeeze stability stable stack staff stage stain stair stake stamp stand
    standard standing star stare start state statement station statistics status
    stay steady steal steam steel steep steer stem step stick stiff still
    stimulate stimulus stir stock stomach stone stood stop storage store storm
    story stove straight strain strange stranger strategic strategy straw stream
    street strength strengthen stress stretch strict strictly strike string strip
    stroke strong strongly structure struggle stuck student studio study stuff
    stumble stupid style subject submit subsequent substance substantial
    substantially subtle suburb succeed success successful successfully such suck
    sudden suddenly sue suffer sufficient sugar suggest suggestion suicide suit
    suitable suite sum summary summer summit sun Sunday sunlight sunny super
    superior supermarket supervise supervisor supply support supporter suppose
    supposed supreme sure surely surface surgeon surgery surprise surprised
    surprising surprisingly surround survey survival survive survivor suspect
    suspend suspicion sustain swallow swear sweat sweep sweet swell swept swim
    swing switch symbol symptom syndrome system table tablet tackle tag tail
    take tale talent talk tall tank tap tape target task taste tax taxi tea
    teach teacher teaching team tear technical technique technology teen teenager
    telephone telescope television tell temper temperature temple temporary ten
    tend tendency tennis tension tent term terminal terms terrible terribly
    territory terror terrorism terrorist test testify testimony text than thank
    thanks that the theater their theirs them theme themselves then theory
    therapy there therefore these they thick thief thin thing think thinking
    third thirty this those though thought thousand thread threat threaten
    three threw throat through throughout throw thrown thumb thus ticket tide
    tie tight tightly till timber time timing tiny tip tire tired tissue title
    to tobacco today toe together toilet token told tolerate toll tomato
    tomorrow tone tongue tonight too took tool tooth top topic tore torn toss
    total totally touch tough tour tournament toward towards tower town toy
    trace track trade tradition traditional traffic tragedy trail train training
    trait transaction transfer transform transformation transit transition
    translate translation transmission transmit transport trap trash trauma
    travel tray treasure treat treatment treaty tree tremendous trend trial
    tribe trick tried trigger trim trip triumph troop tropical trouble truck
    true truly trust truth try tube tuck Tuesday tune tunnel turkey turn twelve
    twenty twice twin twist two type typical typically ugly ultimate ultimately
    umbrella unable uncertain uncle under undergo understand understanding
    undertake undo unexpected unfortunately unhappy uniform union unique unit
    unite united unity universal universe university unknown unless unlike
    unlikely until unusual up update upon upper upset upstairs urban urge us
    use used useful user usual usually utility utilize vacation vaccine vacuum
    vague valid valley valuable value van vanish variable variation variety
    various vary vast vegetable vehicle vendor venture verbal verdict version
    versus very vessel veteran via victim victory video view viewer village
    violate violation violence violent virtually virtue virus visible vision
    visit visitor visual vital vitamin vocal voice volume voluntary volunteer
    vote voter vs vulnerable wage waist wait wake walk wall wander want war
    warm warmth warn warning warrant warrior was wash waste watch water wave
    way we weak weaken weakness wealth wealthy weapon wear weather web wedding
    Wednesday week weekend weekly weigh weight weird welcome welfare well went
    were west western wet whale what whatever wheat wheel when whenever where
    whereas wherever whether which while whip whisper white who whoever whole
    whom whose why wide widely widespread widow width wife wild wildly will
    willing win wind window wine wing winner winter wipe wire wisdom wise wish
    with withdraw within without witness woman women won wonder wonderful wood
    wooden wool word work worker working workout works workshop world worried
    worry worse worship worst worth would wound wrap wrist write writer writing
    written wrong wrote yard yeah year yell yellow yes yesterday yet yield you
    young younger youngest your yours yourself yourselves youth zone
    """
    .split()
)


def _strip_common_suffixes(word: str) -> list[str]:
    """Return candidate base forms after basic inflectional suffix stripping."""
    bases = [word]
    if word.endswith("ies") and len(word) > 4:
        bases.append(word[:-3] + "y")
    if word.endswith("es") and len(word) > 4:
        bases.append(word[:-2])
    if word.endswith("s") and len(word) > 3:
        bases.append(word[:-1])
    if word.endswith("ied") and len(word) > 4:
        bases.append(word[:-3] + "y")
    if word.endswith("ed") and len(word) > 4:
        bases.append(word[:-2])
        bases.append(word[:-1])
    if word.endswith("ing") and len(word) > 5:
        stem = word[:-3]
        bases.append(stem)
        bases.append(stem + "e")
        if len(stem) >= 2 and stem[-1] == stem[-2]:
            bases.append(stem[:-1])
    if word.endswith("ly") and len(word) > 4:
        bases.append(word[:-2])
        if word.endswith("ily") and len(word) > 5:
            bases.append(word[:-3] + "y")
    if word.endswith("er") and len(word) > 4:
        bases.append(word[:-2])
        bases.append(word[:-1])
    if word.endswith("est") and len(word) > 5:
        bases.append(word[:-3])
        bases.append(word[:-2])
    if word.endswith("ment") and len(word) > 6:
        bases.append(word[:-4])
    if word.endswith("ness") and len(word) > 6:
        bases.append(word[:-4])
    return bases


def _is_common_english(word: str) -> bool:
    """Return True if word or its inflected base is in the common English stopset."""
    low = word.lower().strip("'")
    if low in _COMMON_ENGLISH_WORDS:
        return True
    if "-" in low:
        parts = [p for p in low.split("-") if p]
        if parts and all(p in _NUMBER_WORDS for p in parts):
            return True
        return False
    for base in _strip_common_suffixes(low):
        if base in _COMMON_ENGLISH_WORDS:
            return True
    return False


def _normalize_for_glossary_match(text: str) -> str:
    """Normalize Persian Yeh/Kaf and collapse space/ZWNJ for tolerant matching."""
    normed = normalize_persian_chars(text or "")
    return re.sub(r"[\s\u200c]+", " ", normed).strip()


def _source_term_present(source_text: str, source_term: str) -> bool:
    """Check whether source_term matches in source_text with word/phrase boundaries."""
    term = source_term.strip()
    if not term:
        return False
    escaped = re.escape(term)
    prefix = r"(?<!\w)" if term[0].isalnum() or term[0] == "_" else ""
    suffix = r"(?!\w)" if term[-1].isalnum() or term[-1] == "_" else ""
    pattern = re.compile(f"{prefix}{escaped}{suffix}", re.IGNORECASE)
    return bool(pattern.search(source_text))


def check_translation_quality(
    source_text: str,
    translated_text: str,
    glossary: list[GlossaryEntry],
) -> list[str]:
    """Run deterministic QA checks on translated Persian output.

    Flags:
    - Foreign-script leakage (Greek/Cyrillic/CJK/Devanagari/Thai/Hebrew) not present in source_text.
    - Locked glossary mismatches when source_term appears in source_text.
    - Largely untranslated Latin-dominant output when source_text is >= 40 chars.
    """
    warnings: list[str] = []
    src = source_text or ""
    trans = translated_text or ""
    src_chars = set(src)

    # 1. Foreign-script leakage check
    for script_name, pattern in _SCRIPT_RANGES:
        leaked_tokens: list[str] = []
        for match in pattern.finditer(trans):
            token = match.group(0)
            if any(ch not in src_chars for ch in token):
                if token not in leaked_tokens:
                    leaked_tokens.append(token)
        if leaked_tokens:
            sample = ", ".join(leaked_tokens[:3])
            warnings.append(f"Foreign script leakage ({script_name}): {sample}")

    # 2. Locked glossary check
    norm_trans = _normalize_for_glossary_match(trans)
    for entry in glossary:
        src_term = entry.source_term.strip()
        tgt_term = entry.target_term.strip()
        if not src_term or not tgt_term:
            continue
        if _source_term_present(src, src_term):
            norm_tgt = _normalize_for_glossary_match(tgt_term)
            if norm_tgt and norm_tgt not in norm_trans:
                warnings.append(
                    f"Glossary mismatch: '{src_term}' must be rendered as '{tgt_term}'"
                )

    # 3. Severe untranslated output check
    if len(src.strip()) >= 40:
        alpha_chars = [ch for ch in trans if ch.isalpha()]
        if alpha_chars:
            fa_count = sum(1 for ch in alpha_chars if "\u0600" <= ch <= "\u06ff")
            latin_count = sum(1 for ch in alpha_chars if ("a" <= ch.lower() <= "z"))
            fa_ratio = fa_count / len(alpha_chars)
            if fa_ratio < 0.25 and latin_count > fa_count:
                warnings.append("Output appears largely untranslated")

    # 4. Runaway / context-leakage length check
    src_len = len(src.strip())
    trans_len = len(trans.strip())
    if src_len >= 5 and trans_len > max(260, int(src_len * 3.2)):
        warnings.append(
            "Output is disproportionately long (possible context leakage or unsolicited commentary)"
        )

    # 5. Unsolicited translator commentary / markdown explanation leakage
    if _COMMENTARY_LEAK_RE.search(trans) and not _COMMENTARY_LEAK_RE.search(src):
        warnings.append("Output contains unsolicited translator commentary or explanation")

    return warnings


_CAP_WORD = r"[A-Z][A-Za-z0-9'’-]*"
_CONNECTOR = r"(?:of|the|and|in|on|at|to|for|with|by|from|de|la|du|van|von)"
_PHRASE_RE = re.compile(
    rf"\b({_CAP_WORD}(?:\s+(?:{_CONNECTOR}\s+)*{_CAP_WORD})+)\b"
)
_SINGLE_CAP_RE = re.compile(r"\b([A-Z][A-Za-z'’-]{1,})\b")
_LOWER_WORD_RE = re.compile(r"\b([a-z]{6,}|[a-z]{2,}(?:-[a-z]{2,})+)\b")
_ACRONYM_RE = re.compile(r"\b([A-Z]{2,}(?:-[A-Z0-9]{2,})*)\b")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def _extract_snippet(block: str, term: str) -> str:
    """Return a concise <= 180-char sentence snippet containing term."""
    for sent in _SENTENCE_SPLIT_RE.split(block):
        clean = " ".join(sent.split())
        if not clean:
            continue
        if term.lower() in clean.lower():
            if len(clean) <= 180:
                return clean
            idx = clean.lower().find(term.lower())
            start = max(0, idx - 60)
            end = min(len(clean), idx + len(term) + 90)
            snippet = clean[start:end].strip()
            if start > 0:
                snippet = "..." + snippet
            if end < len(clean):
                snippet = snippet + "..."
            return snippet[:180]
    clean_block = " ".join(block.split())
    return clean_block[:180]


def _clean_phrase(raw_phrase: str) -> str:
    """Strip leading common stopwords and possessive suffixes from a capitalized phrase."""
    words = raw_phrase.split()
    while words and words[0].lower().strip("'’") in _LEADING_STOPWORDS:
        words.pop(0)
    if len(words) < 2:
        return ""
    phrase = " ".join(words)
    phrase = re.sub(r"['’]s$", "", phrase).strip()
    if len(phrase.split()) < 2:
        return ""
    return phrase


def _is_mid_sentence(block: str, start_idx: int) -> bool:
    """Return True if token at start_idx is mid-sentence (not block start or after .!?)."""
    prefix = block[:start_idx].rstrip()
    if not prefix:
        return False
    # Strip opening/closing quotes immediately before the word
    trimmed = prefix.rstrip("\"'“”‘’«»(").rstrip()
    if not trimmed:
        return False
    last_ch = trimmed[-1]
    if last_ch in ".!?\n":
        return False
    return True


def mine_book_term_candidates(
    blocks_text: list[str],
    max_candidates: int = 80,
) -> list[dict[str, Any]]:
    """Deterministically mine recurring proper nouns, phrases, acronyms, and neologisms."""
    if not blocks_text or max_candidates <= 0:
        return []

    counts: dict[tuple[str, str], int] = defaultdict(int)
    display_term: dict[tuple[str, str], str] = {}
    contexts: dict[tuple[str, str], list[str]] = defaultdict(list)

    def _record(kind: str, canonical: str, raw: str, block: str) -> None:
        key = (kind, canonical)
        counts[key] += 1
        if key not in display_term:
            display_term[key] = raw
        if len(contexts[key]) < 2:
            snip = _extract_snippet(block, raw)
            if snip and snip not in contexts[key]:
                contexts[key].append(snip)

    for block in blocks_text:
        if not block or not block.strip():
            continue

        # 1. Multi-word capitalized phrases
        for m in _PHRASE_RE.finditer(block):
            cleaned = _clean_phrase(m.group(1))
            if not cleaned:
                continue
            # Avoid phrases where every word is an acronym or Roman numeral
            if all(w.isupper() for w in cleaned.split()):
                continue
            _record("phrase", cleaned.lower(), cleaned, block)

        # 2. Single capitalized proper nouns appearing mid-sentence
        for m in _SINGLE_CAP_RE.finditer(block):
            token = re.sub(r"['’]s$", "", m.group(1))
            if len(token) < 2 or token.isupper():
                continue
            if not any(ch.islower() for ch in token):
                continue
            if token.lower() in _PROPER_NOUN_EXCLUDES:
                continue
            if not _is_mid_sentence(block, m.start()):
                continue
            _record("proper_noun", token.lower(), token, block)

        # 3. Recurring lowercase neologisms / compound / hyphenated domain words
        for m in _LOWER_WORD_RE.finditer(block):
            word = m.group(1)
            if _is_common_english(word):
                continue
            _record("neologism", word, word, block)

        # 4. Recurring ALL-CAPS slogans / acronyms
        for m in _ACRONYM_RE.finditer(block):
            acr = m.group(1)
            if len(acr) < 2:
                continue
            if _ROMAN_NUMERAL_RE.match(acr):
                continue
            if acr.lower() in _COMMON_ENGLISH_WORDS or acr.lower() in _PROPER_NOUN_EXCLUDES:
                continue
            _record("acronym", acr, acr, block)

    # Fold plural -s neologisms into singular if singular also appears
    neo_keys = [k for k in list(counts.keys()) if k[0] == "neologism"]
    for kind, term in neo_keys:
        if term.endswith("s") and not term.endswith("ss"):
            singular_key = (kind, term[:-1])
            if singular_key in counts:
                counts[singular_key] += counts.pop((kind, term))
                for snip in contexts.pop((kind, term), []):
                    if len(contexts[singular_key]) < 2 and snip not in contexts[singular_key]:
                        contexts[singular_key].append(snip)
                display_term.pop((kind, term), None)

    # Also count sentence-initial capitalized instances of already-observed lowercase neologisms
    known_neos = {term for (kind, term) in counts if kind == "neologism"}
    if known_neos:
        cap_sentence_start_re = re.compile(r"(?:^|(?<=[.!?]\s)|(?<=\n))([A-Z][a-z]{5,}|[A-Z][a-z]+(?:-[a-z]{2,})+)\b")
        for block in blocks_text:
            if not block:
                continue
            for m in cap_sentence_start_re.finditer(block):
                low = m.group(1).lower()
                if low in known_neos:
                    counts[("neologism", low)] += 1

    ranked: list[tuple[float, dict[str, Any]]] = []
    for (kind, canonical), count in counts.items():
        if kind == "phrase" and count < 2:
            continue
        if kind == "acronym" and count < 2:
            continue
        if kind == "proper_noun" and count < 3:
            continue
        if kind == "neologism" and count < 3:
            continue

        term = display_term[(kind, canonical)]
        if kind == "phrase":
            word_cnt = len(term.split())
            score = count * 3.0 + word_cnt * 2.0
        elif kind == "neologism":
            score = count * 2.5 + (3.0 if "-" in term else 1.5)
        elif kind == "acronym":
            score = count * 2.2
        else:
            score = count * 2.0

        ranked.append(
            (
                score,
                {
                    "term": term,
                    "count": count,
                    "kind": kind,
                    "sample_context": " | ".join(contexts[(kind, canonical)][:2]),
                },
            )
        )

    ranked.sort(key=lambda item: (-item[0], -item[1]["count"], item[1]["term"].lower()))
    return [item[1] for item in ranked[:max_candidates]]


def format_mined_candidates_for_prompt(candidates: list[dict[str, Any]]) -> str:
    """Format mined term candidates into a compact prompt section for LLM curation."""
    if not candidates:
        return ""
    lines = ["Mined whole-book recurring term candidates (select only genuine domain/worldbuilding/entity terms):"]
    snippets_added = 0
    for item in candidates[:35]:
        term = item.get("term", "")
        kind = item.get("kind", "")
        count = item.get("count", 0)
        ctx_part = ""
        if kind in ("neologism", "acronym") and snippets_added < 10:
            ctx = str(item.get("sample_context") or "").strip()
            if ctx:
                short_ctx = (ctx[:67] + "...") if len(ctx) > 70 else ctx
                ctx_part = f' | "{short_ctx}"'
                snippets_added += 1
        lines.append(f"- {term} ({kind}, {count}x){ctx_part}")
    return "\n".join(lines)
