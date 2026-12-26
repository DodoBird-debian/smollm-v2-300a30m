"""Generate full 100-prompt side-by-side annotated review (188.6M vs 232.5M) from verbatim JSON results."""
from __future__ import annotations

import json
from pathlib import Path

# Hand-reviewed verdict ("232.5M", "188.6M", or "Tie") and prompt-specific commentary for all 100 prompts.
REVIEWS: dict[int, tuple[str, str]] = {
    # --- Part A: 25 Unseen Validation Docs (Q1-Q25) ---
    1: ("232.5M", "188.6M derails into random bullet words ('chart/potential/sticky'); 232.5M stays fluent on language/translation context before drifting to French history."),
    2: ("188.6M", "Big 188.6M win: nails 'Name System (DNS)' + 'DNSSEC' matching ground truth verbatim, whereas 232.5M sampled 'Name Areas' and drifted into U.S. history."),
    3: ("232.5M", "Clear 232.5M win: completes subword 'Bi' -> 'omass' (exact GT match!) and stays grounded on renewable energy & biofuels, while 188.6M chose 'oproducts'."),
    4: ("Tie", "Both miss 'Cherry Hill, N.J.' (education/math news) — 188.6M guesses 'New York' urban prose, 232.5M treats 'Cherry Hill' as a plant/vegetable."),
    5: ("Tie", "Rare Irish Gaelic Easter prompt trips both checkpoints; 188.6M hallucinates a Wikipedia table while 232.5M loops on left/right prose."),
    6: ("Tie", "Both keep clean biomedical grammar after 'white blood cells', though both miss immune/reticuloendothelial function (temperature vs. hair/skin)."),
    7: ("188.6M", "188.6M nails 'mutation occurs in the genome... mtDNA' right on genetics GT; 232.5M stays on genetics ('gene/DNA/gene expression') but hallucinates 'gene is a protein'."),
    8: ("232.5M", "Standout 232.5M win! From 'Journal of Athletic Training' alone it predicts 'concussion... causes and symptoms of a concussion' — matching the exact hidden GT topic!"),
    9: ("232.5M", "Clear 232.5M win: completes 'U.' -> 'S. population in 2010' + alcohol-related fatality rates (nearly verbatim to GT 'S. population level'), vs. 188.6M's 'S. National Library of Medicine'."),
    10: ("Tie", "Both correctly infer a book/author review from the credits header, though 188.6M repeats 'book' clumsily while 232.5M drifts into Bible/Jewish history."),
    11: ("Tie", "Minimal faculty directory table row gives almost no topic signal; both break out of pipe-table format into unrelated historical/military prose."),
    12: ("232.5M", "Neither completes 'CH' -> 'LAMYDIA' cleanly, but 232.5M stays coherent on infectious disease transmission & immune system whereas 188.6M mixes ticks + Tuberculosis + fake URL."),
    13: ("Tie", "Both pick up the classroom/essay genre ('presentation' vs. 'Essay on the Great Fire'), neither tracks 'Classical to Urban Wilderness' deeply."),
    14: ("232.5M", "232.5M parses '- Smallman-Dudhorn (1883-1945)' as a proper British author/biography entry in London; 188.6M invents nonsensical bullet lists ('Dollar Bombs')."),
    15: ("188.6M", "188.6M stays on the slide-deck Q&A register with plant temperatures (even if numbers are off); 232.5M drifts into blog comments and garbled 'root ball'."),
    16: ("232.5M", "Strong 232.5M win: nails 'time.' + stays directly on 'US-based freight industry' executive quote, while 188.6M hallucinates '9 billion people live in the U.S.'"),
    17: ("232.5M", "232.5M correctly recognizes Walden as a 'very interesting book' (GT: influential book in American literature), whereas 188.6M confuses the book with a farmer 'in the sky'."),
    18: ("188.6M", "188.6M keeps 'Arabian Plate.' intact and discusses Earth's crust; 232.5M splits 'Plate' -> 'Plateau' and mixes Islamic Plateau + Sahara + Zeta Mountains."),
    19: ("Tie", "Both preserve the Wikipedia infobox `||` pipe-table syntax faithfully from just `|Highest`, though both fill in noisy numeric rows."),
    20: ("232.5M", "Both stay on aquatic geography; 232.5M cleanly keeps 'Indian River Lagoon' in context ('largest freshwater lakes...'), though 188.6M's 'habitats/wetlands' is also solid."),
    21: ("232.5M", "Clean 232.5M win: completes `Oct` -> `. 30, 2017` (exact date style of GT `. 30, 2014`) and stops cleanly on `<eos>`, vs. 188.6M's odd `Oct. 1-May 4th`."),
    22: ("Tie", "Both miss ballistics/bore gauge — 188.6M jumps to MRI lab experiments, 232.5M stays on 'ball' word association ('baseball' / joke)."),
    23: ("188.6M", "188.6M keeps botanical/etymology register matching 'Juniper' ('species that resembles a cork... The word White'); 232.5M drifts into random bird lines."),
    24: ("232.5M", "Big 232.5M win: nails exact present tense `viol` -> `ates` (GT: `ates the spirit and letter`) and stays in constitutional/legal monument prose; 188.6M used past tense `ated`."),
    25: ("Tie", "Both flip the negative framing of 'Salted toddler food / Processed food' into generic 'a lot of health benefits' diet copy."),

    # --- Part B: 25 Seen Training Docs (Q26-Q50) ---
    26: ("188.6M", "Both generate valid 3-digit ISSN endings (no verbatim memorization — good!); 188.6M continues with relevant public-health NIOSH prose while 232.5M emits `<eos>` immediately."),
    27: ("Tie", "Neither memorizes Tupac's death from the single seen pass; both complete the date syntax cleanly and drift into unrelated U.S. events (IUCN vs. House ceremony)."),
    28: ("232.5M", "Both nail subword `Cont` -> `raction`! 232.5M keeps the bullet list format (`- Lack of Weight Loss`, `- Normal Body Metabolic Syndrome`) cleaner than 188.6M's `- Muscles and muscles`."),
    29: ("232.5M", "232.5M stays crisp and natural on AI evolution (`development of artificial intelligence for the future... Python... humanoid-shaped computers`), less repetitive than 188.6M."),
    30: ("188.6M", "Both write fluent biomedical abstracts on gut microbiome; 188.6M stays tighter on bacterial/fungal & immune response while 232.5M drifts slightly to 'skin conditions' + diabetes."),
    31: ("Tie", "Both stay scientific (chemistry/astronomy) but understate 14C's 50,000-year range as '60-80 years' / '100 years' — confirming no rote memorization."),
    32: ("232.5M", "232.5M nails the Q&A forum structure (`asks the following questions:` + bullet questions); 188.6M assumes a pregnancy medical forum from '26 year old female'."),
    33: ("232.5M", "Both get tripped into 'growing season' by the word 'farmland', but 232.5M recovers back onto 'aircraft that flew' matching the Drone prompt; 188.6M drifts to fires."),
    34: ("232.5M", "232.5M stays coherent on school-district technology reimbursement; 188.6M hallucinates '10.9 million students born with cyberbullying'."),
    35: ("188.6M", "Both nail `breeding` -> `season`; 188.6M stays on animal appearance/coloring of a brown hare while 232.5M confuses 'hare' with a tree/plant."),
    36: ("Tie", "Both miss the 'FAFSA' acronym (`USD` vs `DLP`), but both maintain plausible U.S. higher-ed / student-aid / financial program register."),
    37: ("232.5M", "Clean 232.5M win: preserves the exact markdown bullet-list format with on-topic policy items (`International Business and Law`, `Political Economy`, `Environmental Law`) before a brief loop."),
    38: ("232.5M", "Both nail `as experts say.`! 232.5M stays tightly on COVID-19 pandemic & coronavirus mortality; 188.6M drifts into generic antibiotics/type-2 diabetes."),
    39: ("Tie", "Both nail subword `torn` -> `ado` / `adoes!` and miss the Excel chart pun (treating it as literal weather), which is natural at 0.2B tokens."),
    40: ("188.6M", "188.6M writes coherent animal physiology/behavioral prose; 232.5M starts with 'a plant' before recovering cleanly onto human/animal behavior and physiology."),
    41: ("Tie", "Both miss 'hair shedding' and jump to 'part of a healthy diet' (232.5M at least connects to skin/body health)."),
    42: ("232.5M", "232.5M keeps the house name 'Lanherne' anchored across sentences instead of drifting into 'Homer's birth' + 'Biblical'."),
    43: ("Tie", "Generic 'In the past several years' prompt with little context; 232.5M produces cleaner formal report prose (IMF/medical sample) than 188.6M's rambling object-on-tree."),
    44: ("232.5M", "232.5M stays directly on academic research/teaching/training programs ('improve the way we teach, research or train'); 188.6M writes slightly clunky anthropology boilerplate."),
    45: ("232.5M", "Huge 232.5M win: 'Players make decisions based on rules... formative approach towards specific actions' stays tightly on game facilitation, whereas 188.6M wrote nonsense ('want to be a boy/girl')."),
    46: ("232.5M", "232.5M nails tool/machinery vocabulary ('wheels, tools and machines') before drifting to molecules; 188.6M picks 'heaters'."),
    47: ("188.6M", "188.6M keeps marine/aquatic bullet structure ('mammals... trap and kill fish... habitats'); 232.5M drifts into 'largest dragon'."),
    48: ("232.5M", "232.5M produces a realistic conditional + tutorial/code-lesson register ('then it will be shown on the left... above code for this lesson about the letter S')."),
    49: ("188.6M", "188.6M gives a much cleaner political-history continuation ('first to resent war... fight for their destiny... leaders'); 232.5M sounds slightly inverted ('resent that freedom... accepted')."),
    50: ("232.5M", "232.5M stays firmly in astronomy ('small red dwarf... stars... solar system... Milky Way... Capella') even while mixing galaxy/star; 188.6M invents 'Standing a Car'."),

    # --- Part C: 50 General Knowledge, Reasoning & Q&A (Q51-Q100) ---
    51: ("188.6M", "188.6M immediately nails 'of its gravity' (core physics cause!) before drifting; 232.5M misses gravity and drifts into vague solar-system prose."),
    52: ("232.5M", "232.5M reads much smoother ('enables us to understand and control the universe... idea of gravity'), less circular than 188.6M's 'formation of gravity'."),
    53: ("232.5M", "Neither recalls 299,792 km/s yet, but 232.5M stays in real theoretical-physics territory (mass decay, gravitational field, particle/wave, quantum gravity) vs. 188.6M's meaningless percentages."),
    54: ("232.5M", "Neither recalls inertia yet, but 232.5M stays on 'laws of motion' + 'second law of motion' + 'physical motion' instead of confusing it with gravity like 188.6M."),
    55: ("232.5M", "232.5M actually mentions 'sun's radiation... reflected back to Earth... A solar eclipse is a period of time when the Moon is directly...' — noticeably closer to alignment mechanics than 188.6M."),
    56: ("188.6M", "188.6M cleanly states 'process by which plants are able to produce energy' + 'produces and stores nutrients'; 232.5M drifts into aqueous carbonate chemistry."),
    57: ("188.6M", "188.6M nails 'define chromosome structure' + 'nucleosides or RNA' (real molecular biology!), whereas 232.5M loops repetitively on the word 'DNA'."),
    58: ("232.5M", "Clear 232.5M win: completes 'pumps oxygenated blood through arteries to the lungs' (real cardiopulmonary organ + breathing context) vs. 188.6M's circular 'walls of the arteries'."),
    59: ("188.6M", "188.6M correctly links mitochondria to 'contain all of their energy... store energy', though it drifts to planets; 232.5M confuses cells with neurons/brain."),
    60: ("232.5M", "Standout 232.5M win! Jumps from 188.6M's 'entering a dead cell' to 'preventing them from spreading... Nature... body's immune system by using human antibodies to fight infections and viruses'."),
    61: ("232.5M", "Neither recalls H2O/hydrogen+oxygen yet, but 232.5M stays in real chemistry (carbon dioxide, gases, nitrogen, chemical reaction, hydrocarbon/PFOA) vs. 188.6M's 'material in a pot'."),
    62: ("Tie", "Both nail the exact opening word 'properties.' — 188.6M lists thermal/physical properties, 232.5M shifts to element mass formulas & magnesium."),
    63: ("232.5M", "Strong 232.5M win: completes 'along our planet's surface. The Earth's crust... rocky surface' vs. 188.6M's nonsensical 'Stormwater level / Permits/poundage'."),
    64: ("232.5M", "232.5M is more natural on hydrology ('flow, circulation patterns and temperature... stream'); neither yet names evaporation/condensation/precipitation."),
    65: ("188.6M", "188.6M at least brings in pH ('pH of 4.5-10') and 'molecules in the solution'; 232.5M gets stuck in a 'reaction/base' repetition loop."),
    66: ("188.6M", "188.6M connects Industrial Revolution to 'factories became more complex'; 232.5M places the 18th/19th-century revolution 'in the 1920s' + WWII."),
    67: ("232.5M", "232.5M stays firmly in ancient Mediterranean empires ('in the region. The Greek Empire... military... Roman Empire') instead of jumping to WWII like 188.6M."),
    68: ("232.5M", "Neither recalls the invasion of Poland yet, but 232.5M stays in European/German/Soviet WWII actors vs. 188.6M's invented 'U.S.-Iranian Treaty'."),
    69: ("188.6M", "188.6M stays on 'printing press' & 'use of printing'; 232.5M misreads Gutenberg as a Renaissance painter."),
    70: ("232.5M", "232.5M places Ancient Egypt in the 'early Bronze Age... settlement... temples' (real historical periodization!), vs. 188.6M's incoherent 'Romans were not an hour old'."),
    71: ("232.5M", "Neither outputs 'Paris' yet, but 232.5M at least names a real French city ('Toulouse') instead of 188.6M's 'largest city in the world... West Germany'."),
    72: ("188.6M", "Big 188.6M win: nails 'large-scale biodiversity... wide variety of habitats... World Wildlife Fund (WWF)'; 232.5M drifts into a single tropical shrub in Mexico."),
    73: ("Tie", "Both fail to place Mount Everest in the Himalayas/Nepal — 188.6M puts it 'on the Moon', 232.5M mixes up 'island of Nayos / Sardinia' (though 232.5M uses real km/mi geography syntax)."),
    74: ("188.6M", "Clear 188.6M win: nails 'covering nearly two-thirds of its surface' (accurate global ocean fact!) + marine life; 232.5M confuses it with the Mediterranean."),
    75: ("188.6M", "188.6M correctly notes 'Atlantic Ocean' and 'one of the least populated regions on Earth'; 232.5M places it between Tajikistan and Yucatan."),
    76: ("Tie", "Neither defines 'divisible only by 1 and itself' yet — both produce math-adjacent prose without locking onto the formal definition."),
    77: ("Tie", "Neither states `a^2 + b^2 = c^2` yet — 188.6M drifts to angles/spheres, 232.5M loops on 'minimum/maximum'."),
    78: ("Tie", "Neither states `pi * r^2` yet — 232.5M at least uses real circle terms ('diameter of a circle', 'Answer: (1)'), 188.6M uses 'perimeter (a)'."),
    79: ("Tie", "Neither computes `60 * 3 = 180 miles` yet — 232.5M at least stays on train speed ('speed of sound... train traveling at 50 miles per hour') vs. 188.6M's 'travels to the Moon'."),
    80: ("232.5M", "232.5M gives a cleaner statistical/data framing ('likelihood of a situation... data is collected and transmitted, then analyzed') vs. 188.6M's repetitive 'problem' loop."),
    81: ("188.6M", "188.6M hits closer to the real CPU definition ('responsible for a specific set of tasks... operate your system'); 232.5M invents 'measuring the speed... spectrum data'."),
    82: ("232.5M", "Neither names TCP/IP or HTTP yet, but 232.5M lists real web platforms ('Facebook, Twitter, and YouTube... web pages') instead of 188.6M's 'the Internet, the internet and internet'."),
    83: ("232.5M", "232.5M avoids 188.6M's contradiction ('without increasing renewable electricity') and stays grounded on rising renewable demand & 'green' solar energy."),
    84: ("232.5M", "Neither recalls 'weights/parameters' yet, but 232.5M stays cleanly inside AI/pattern-recognition framing ('useful feature... artificial intelligence') vs. 188.6M's 'art class'."),
    85: ("188.6M", "188.6M nails 'from one side of the circuit to another... electric circuit... voltage'; 232.5M breaks into fragmented photon/wave lines."),
    86: ("232.5M", "Neither recalls Hamlet/Macbeth/Romeo & Juliet yet, but 232.5M lands in the right era & English royal milieu ('by 1640... plays, like the Tudors') vs. 188.6M's 1770s dates."),
    87: ("232.5M", "232.5M hits real Renaissance art history ('artistic world of the ancient Greek world... Middle Ages... art of painting... aesthetics'), much sharper than 188.6M's 'paint and paint'."),
    88: ("Tie", "Neither recalls Bach/Mozart/Beethoven yet — both invent plausible-sounding European/classical names and stay in music-history register."),
    89: ("232.5M", "Clear 232.5M win: defines metaphor as 'often described as the personification of words or phrases. A verse has a distinct meaning...' — much closer to figurative language than 188.6M."),
    90: ("188.6M", "188.6M stays solidly in academic philosophy-book register ('major theme in the Greek world... earliest examples of the ancient Greeks'); 232.5M drifts strangely to 'sinners / The Bible'."),
    91: ("232.5M", "Huge 232.5M commonsense win! 232.5M immediately grasps that an ice cube on a hot day will **melt** ('melt the ice... melt for several hours'), whereas 188.6M talked about sunscreen & home humidity."),
    92: ("232.5M", "Clear 232.5M win: nails 'maintain a healthy lifestyle' + accurate medical terminology ('cardiovascular disease, diabetes mellitus'), improving on 188.6M's 'maintain healthy eating'."),
    93: ("188.6M", "188.6M naturally predicts 'see a cloud of rain' from dark clouds & thunder; 232.5M drifts into poetic questions about sunshine."),
    94: ("188.6M", "188.6M finishes cleanly ('helps them learn to understand more words... reading, grammar, spoken language, and spelling'); 232.5M repeats 'vocabulary and vocabulary'."),
    95: ("232.5M", "Huge 232.5M commonsense win! Moves from 188.6M's wrong 'helps you stay hydrated' to 'protect you from the harmful effects of these toxins... clean hand sanitizer'."),
    96: ("Tie", "Direct Q&A format (`Question:/Answer:`) still trips both base checkpoints — 188.6M stays loosely on space/light, 232.5M loops on religious Q&A syntax."),
    97: ("Tie", "Both fail direct Q&A on mammals vs. reptiles — 188.6M talks about insects, 232.5M talks about species/animals in the home."),
    98: ("Tie", "Both fail aerodynamic lift in Q&A format — 188.6M at least mentions 'aircraft / air-powered engines', 232.5M produces 'Airplanes are not airplanes'."),
    99: ("188.6M", "Neither cites Earth's axial tilt yet, but 188.6M directly discusses winter/fall/summer seasonal temperatures while 232.5M generates a multiple-choice quiz instead of answering."),
    100: ("232.5M", "Neither cites the Moon's gravity yet, but 232.5M writes coherent ocean-ecosystem/climate prose without 188.6M's hallucinated 'Steven Weinberg and her colleagues'."),
}


def clean(s: str | None) -> str:
    if s is None:
        return ""
    return s.replace("\n", " ↵ ").replace("|", "\\|")


def main() -> None:
    d1 = json.loads(Path("docs/results_188m.json").read_text())
    d2 = json.loads(Path("docs/results_233m.json").read_text())
    r1, r2 = d1["results"], d2["results"]
    assert len(r1) == len(r2) == 100
    assert len(REVIEWS) == 100

    # Compute exact scorecard by split
    splits = ["data_val_unseen", "data_train_seen", "general"]
    tally = {s: {"232.5M": 0, "188.6M": 0, "Tie": 0} for s in splits}
    for a in r1:
        v, _ = REVIEWS[a["q_num"]]
        tally[a["split"]][v] += 1
    tot_233 = sum(t["232.5M"] for t in tally.values())
    tot_188 = sum(t["188.6M"] for t in tally.values())
    tot_tie = sum(t["Tie"] for t in tally.values())

    v1, v2 = d1["val_32k"], d2["val_32k"]
    lines: list[str] = []
    lines.append("# SmolLM v2 (299.2M / 27.6M Active) — Full 100-Prompt Side-by-Side Review (`188.6M` vs. `232.5M`)\n")
    lines.append(
        "Every single one of the **100 identical prompts** (`25` unseen `val.bin` + `25` seen `train.bin` + `50` general knowledge/Q&A), "
        "sampled identically (`T=0.65, top_k=40, rep_penalty=1.15, seed=42, max_new=48`) on paused checkpoints "
        "**`step 5,755` (`188.57M`, 32K PPL `43.77`)** vs. **`step 7,097` (`232.54M`, 32K PPL `39.08`)**, "
        "with an individual verdict and honest engineering critique on **all 100 prompts**.\n"
    )

    lines.append("## 1. Overall Scorecard (`188.6M` vs. `232.5M` Across All 100 Prompts)\n")
    lines.append("| Split | Prompts | `232.5M` Better | `188.6M` Better | Tie | Win Rate (excl. ties) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    split_labels = {
        "data_val_unseen": "Part A — Unseen Val Data (`val.bin`)",
        "data_train_seen": "Part B — Seen Train Data (`train.bin`)",
        "general": "Part C — General Knowledge & Q&A",
    }
    for s in splits:
        w2, w1, ti = tally[s]["232.5M"], tally[s]["188.6M"], tally[s]["Tie"]
        wr = 100.0 * w2 / max(1, w2 + w1)
        lines.append(f"| {split_labels[s]} | {w2+w1+ti} | **{w2}** | {w1} | {ti} | **{wr:.1f}%** |")
    wr_tot = 100.0 * tot_233 / max(1, tot_233 + tot_188)
    lines.append(f"| **TOTAL** | **100** | **{tot_233}** | **{tot_188}** | **{tot_tie}** | **{wr_tot:.1f}% (`{tot_233}:{tot_188}`)** |\n")

    lines.append("## 2. Quantitative Metrics Delta (`32K` Held-Out Val & 3-Way Ablations)\n")
    lines.append("| Metric | `188.57M` (`step 5,755`) | `232.54M` (`step 7,097`) | Delta (`+44.0M` tokens) |")
    lines.append("|---|---:|---:|---:|")
    lines.append(f"| **Full Model Val NLL / PPL (32K)** | `{v1['full_nll']:.4f}` (`{v1['full_ppl']:.2f}`) | **`{v2['full_nll']:.4f}` (`{v2['full_ppl']:.2f}`)** | **`{v2['full_nll']-v1['full_nll']:+.4f}` nats (`{v2['full_ppl']-v1['full_ppl']:+.2f}` PPL)** |")
    lines.append(f"| **Looping (`R=2`) Δ NLL** | `+{v1['loop_delta_nats']:.4f}` | **`+{v2['loop_delta_nats']:.4f}`** | **`{v2['loop_delta_nats']-v1['loop_delta_nats']:+.4f}`** *(2.0× 50M gain!)* |")
    lines.append(f"| **Engram N-gram Δ NLL** | `+{v1['engram_delta_nats']:.4f}` | **`+{v2['engram_delta_nats']:.4f}`** | `{v2['engram_delta_nats']-v1['engram_delta_nats']:+.4f}` |")
    lines.append(f"| **Unigram PLE Δ NLL** | `+{v1['ple_delta_nats']:.4f}` | **`+{v2['ple_delta_nats']:.4f}`** | `{v2['ple_delta_nats']-v1['ple_delta_nats']:+.4f}` |\n")

    lines.append("## 3. Big-Picture Takeaway Before Reading All 100\n")
    lines.append(
        f"- **`232.5M` wins decisively (`{tot_233}` wins vs. `{tot_188}` for `188.6M`, `{tot_tie}` ties — `{wr_tot:.1f}%` decisive win rate)** "
        "on the exact same stochastic seed, with the biggest leaps in **domain grounding** (Q3 biomass/biofuels, Q8 athletic concussions, Q9 U.S. population/alcohol stats, Q16 freight industry, Q24 constitutional syntax, Q37 bullet lists, Q45 game rules, Q60 vaccines/antibodies, Q63 plate tectonics/Earth's crust) and **everyday commonsense** (Q91 ice melting, Q92 healthy lifestyle, Q95 washing hands/hygiene)."
    )
    lines.append(
        "- **Why `188.6M` still wins some individual draws:** At `T=0.65` sampling on `~0.2B`-token base models, individual random trajectories still have high variance (e.g., `188.6M` caught DNS on Q2, gravity on Q51, Amazon biodiversity on Q72, Pacific two-thirds on Q74)."
    )
    lines.append(
        "- **What both still lack (expected at `PPL 39–44`):** Hard world-entity facts (`Paris`, `299,792 km/s`, `Himalayas`), arithmetic (`60 × 3 = 180`), formal math definitions, and zero-shot `Question:/Answer:` instruction compliance — all classic milestones that emerge between `400M–1B+` tokens (projected `PPL ~26.7`) and post-training SFT.\n"
    )

    for split_key, heading in [
        ("data_val_unseen", "4. Part A — 25 Unseen Validation Data Prompts (`val.bin`, Q1–Q25)"),
        ("data_train_seen", "5. Part B — 25 Seen Training Data Prompts (`train.bin`, Q26–Q50)"),
        ("general", "6. Part C — 50 General Knowledge, Reasoning & Q&A Prompts (Q51–Q100)"),
    ]:
        lines.append(f"## {heading}\n")
        if split_key == "general":
            lines.append("| # | Category | Prompt | `188.6M` Response | `232.5M` Response | Winner | Review Comment |")
            lines.append("|---:|---|---|---|---|---|---|")
            for a, b in zip(r1, r2):
                if a["split"] == split_key:
                    verdict, comment = REVIEWS[a["q_num"]]
                    lines.append(
                        f"| {a['q_num']} | {a['category']} | {clean(a['prompt'])} | "
                        f"{clean(a['response'])} | {clean(b['response'])} | **{verdict}** | {clean(comment)} |"
                    )
        else:
            lines.append("| # | Source | Prompt | `188.6M` Response | `232.5M` Response | Ground Truth | Winner | Review Comment |")
            lines.append("|---:|---|---|---|---|---|---|---|")
            for a, b in zip(r1, r2):
                if a["split"] == split_key:
                    verdict, comment = REVIEWS[a["q_num"]]
                    lines.append(
                        f"| {a['q_num']} | {a['category']} | {clean(a['prompt'])} | "
                        f"{clean(a['response'])} | {clean(b['response'])} | {clean(a['ground_truth'])} | **{verdict}** | {clean(comment)} |"
                    )
        lines.append("")

    md = "\n".join(lines) + "\n"
    Path("docs/EVAL_233M_VS_188M_100Q.md").write_text(md)
    Path("runs/smollm2_300m/eval_233m/compare_233m_vs_188m_annotated.md").write_text(md)
    print(f"Wrote annotated 100-prompt review ({len(md):,} chars) | Score: 232.5M={tot_233}, 188.6M={tot_188}, Tie={tot_tie} ({wr_tot:.1f}%)")
    for s in splits:
        print(f"  {s}: {tally[s]}")


if __name__ == "__main__":
    main()
