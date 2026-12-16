# MCGG Screenshot Data Extraction Notes

- **Source Directory:** `C:\Program Files (x86)\MagicChessGoGo\mcgg_rl_pipeline\Screenshot_data`
- **Inspected At (UTC):** `2026-12-12T11:59:02.459522+00:00`
- **Total Images Inspected:** `248`

## Folder Summary

| Folder | Image Count | Primary Content |
| --- | ---: | --- |
| `Encyclopedia` | 13 | Game rules, stages/rounds, hero pool, shop odds Lv.3–10, commander EXP/upgrade/DMG, gold/interest, season mechanics |
| `Synergy` | 24 | 10 Faction synergies + 10 Role synergies (some threshold numbers use icons -> marked `UNREADABLE / VERIFY_MANUALLY`) |
| `Unit_stats` | 35 | 34 Battle Spell / Magic Crystal detail screens + 1 Faction×Role matrix (`K-088.png`); **no individual unit HP/ATK/cost sheets** |
| `GoGoCards\Blue_Cards` | 7 | Blue-tier Go Go Cards (4 cards per screenshot) |
| `GoGoCards\Purple_Cards` | 20 | Purple-tier Go Go Cards (4 cards per screenshot) |
| `GoGoCards\Orange_Cards` | 28 | Orange-tier Go Go Cards (4 cards per screenshot) |
| `Items` | 121 | Equipment / Regular / Synergy Exclusive / Commander Exclusive / Special items |

---

## 1. Confirmed Core Parameters (High Confidence — Direct Visual Inspection)

### Pool Sizes (`Encyclopedia/K-004.png`, `K-005.png`)
- 1-Gold Hero: **25** per hero
- 2-Gold Hero: **21** per hero
- 3-Gold Hero: **18** per hero
- 4-Gold Hero: **14** per hero
- 5-Gold Hero: **9** per hero

### Shop Refresh Probability by Commander Level (`Encyclopedia/K-004.png`, `K-005.png`)
- Lv.1 – Lv.2: **UNREADABLE / VERIFY_MANUALLY** (not shown in Encyclopedia table; `K-006.png` inset shows an in-match Level 3 example `65%/30%/5%/0%/0%`, which differs from table Lv.3 `60%/30%/10%/0%/0%`)
- Lv.3: 60% / 30% / 10% / 0% / 0%
- Lv.4: 50% / 35% / 15% / 0% / 0%
- Lv.5: 34% / 35% / 30% / 1% / 0%
- Lv.6: 25% / 30% / 40% / 5% / 0%
- Lv.7: 19% / 28% / 42% / 10% / 1%
- Lv.8: 16% / 26% / 35% / 18% / 5%
- Lv.9: 13% / 22% / 25% / 26% / 14%
- Lv.10: 6% / 12% / 22% / 35% / 25%

### Economy, EXP, & Commander Damage (`Encyclopedia/K-002.png`, `K-007.png`, `K-008.png`, `K-009.png`)
- **Round EXP:** +2 EXP at the start of each round.
- **Upgrade Gold Required:** Lv.3→4: `3`, Lv.4→5: `8`, Lv.5→6: `20`, Lv.6→7: `32`, Lv.7→8: `40`, Lv.8→9: `54`, Lv.9→10 (Max): `74`.
- **Interest:** `2 Gold` for every `10 Gold` at end of round, up to a **max of `4 Gold`**.
- **Victory Reward:** `+1 Gold` upon each victory / successful defense.
- **Merge Rule (`K-003.png`):** Every `3` of the same Hero combine to next Star level (max 3-Star).
- **Commander DMG (`K-008.png`):** `Round Base DMG + Total Star Levels of Surviving Units`.
  - Base DMG by Round: `I-2→I-4: 3`, `II-1→II-4: 5`, `II-5→II-6: 6`, `III-1→III-3: 7`, `III-4→III-6: 11`, `IV-1→IV-3: 13`, `IV-4→IV-6: 14`, `V-1→V-5: 15`.
- **Uncertain / Not Shown in Screenshots:** Exact starting gold, base round income per stage, win/lose streak gold table, reroll cost (`K-006.png` refresh icon shows `2` but is blurry — `VERIFY_MANUALLY`), and individual unit HP/ATK/ASPD/cost values.

### UI / Visual Layout Notes (for future CV ROI mapping)
- `Encyclopedia/K-006.png`: Shows bottom-center shop bar with 5 hero slots, lock toggle on left, refresh button (`2` gold) on right, and level/odds bar below (`Level 3 | 65% | 30% | 5% | 0% | 0%`).
- `GoGoCards/*`: 4-column card selection grid; card title in blue/purple/orange banner below artwork, effect text in white box at bottom.
- `Items/*` & `Unit_stats/*`: Left grid of circular icons; right-side detail panel with `Basic` / `Enhanced` toggle, item title, subtitle, stat line, and `Unique Passive` description.
- `Synergy/*`: Modal `Synergy Guide` with icon + title top-left, hero portrait row below title, video preview top-right, and threshold table in center.

---

## 2. Per-Image Inspection Log (All 248 Images)

### Folder: `Encyclopedia` (13 images)

- **`Encyclopedia\K-001.png`** (1023x298): Game Rules | Round | Hero | Commander | Gold | Advanced
- **`Encyclopedia\K-002.png`** (1014x621): Game Rules | Round | Hero | Commander | Gold | Advanced
- **`Encyclopedia\K-003.png`** (1014x621): Game Rules | Round | Hero | Commander | Gold | Advanced
- **`Encyclopedia\K-004.png`** (1014x621): Game Rules | Round | Hero | Commander | Gold | Advanced
- **`Encyclopedia\K-005.png`** (1014x621): Game Rules | Count (Per | Hero) | Lv.3 | Lv.4 | Lv.5
- **`Encyclopedia\K-006.png`** (1014x621): Game Rules | Lv.5 | Lv.6 | Lv.7 | Lv.8 | Lv.9
- **`Encyclopedia\K-007.png`** (1014x621): Game Rules | 'EXP | Round | Hero | Commander | Gold
- **`Encyclopedia\K-008.png`** (1014x621): Game Rules | Round | Hero | Commander | Gold | Advanced
- **`Encyclopedia\K-009.png`** (1014x621): Game Rules | 'Source | Round | Hero | Commander | Gold
- **`Encyclopedia\K-010.png`** (1014x621): Game Rules | Round | Hero | Commander | Gold | Advanced
- **`Encyclopedia\K-011.png`** (1014x621): Game Rules | Round | Hero | Commander | Gold | Advanced
- **`Encyclopedia\K-012.png`** (1014x621): Game Rules | Round | Hero | Commander | Gold | Advanced
- **`Encyclopedia\K-013.png`** (1014x621): Game Rules | Hero again. | Round | Hero | Commander | Gold

### Folder: `GoGoCards\Blue_Cards` (7 images)

- **`GoGoCards\Blue_Cards\K-049.png`** (1019x442): All | Excellentßecru• | Obtain 2 3-Gold | Hero(es). | Orange Cards | Cyclical Sypport
- **`GoGoCards\Blue_Cards\K-050.png`** (1019x442): All | Roc Solid x | Commander gains 20 | Shield. | Orange Cards | Purple Cards
- **`GoGoCards\Blue_Cards\K-051.png`** (1019x442): All | Jump,the Güiit | Gain 11 Commander | EXP. | Orange Cards | Purple Cards
- **`GoGoCards\Blue_Cards\K-052.png`** (1019x442): All | nce aln Fo une | Have 50% chance to | gain 7 Gold, 500/0 | chance to gain 15 Gold. | Orange Cards
- **`GoGoCards\Blue_Cards\K-053.png`** (1019x442): All | Allies' DMG increases | by 1.5% for each | second they remain in | battle, up to 15%. | Orange Cards
- **`GoGoCards\Blue_Cards\K-054.png`** (1019x442): All | Yo-yo Vjnuoso | Obtain a 2-Star Cici and | enhance your Cici's | skill and attributes. | Orange Cards
- **`GoGoCards\Blue_Cards\K-055.png`** (1019x442): Steel Cygone,» | Obtain a 2-Star | Jawhead and enhance | your Jawhead's skill | and attributes.

### Folder: `GoGoCards\Orange_Cards` (28 images)

- **`GoGoCards\Orange_Cards\K-001.png`** (1019x442): All | The. Hunt | Obtain Golden Staff, | Demon Hunter Sword, | Sea Halberd, and 10 | Gold.
- **`GoGoCards\Orange_Cards\K-002.png`** (1019x442): All | -S | Orange Cards | Purple Cards | Blue Cards | erritpry Agreemen
- **`GoGoCards\Orange_Cards\K-003.png`** (1019x442): All | party:s Opening | Increase Hero Capacity | by 1, and gain 3 Gold. | Orange Cards | Purple Cards
- **`GoGoCards\Orange_Cards\K-004.png`** (1019x442): All | • penii@Promotion | Gain 2 Gold. The first | Hero purchase each | round is free. | Orange Cards
- **`GoGoCards\Orange_Cards\K-005.png`** (1019x442): All | Last Resort | Obtain a powerful | random reward! | Orange Cards | Purple Cards
- **`GoGoCards\Orange_Cards\K-006.png`** (1019x442): All | The.More, the Merrier | After the battle, gain 1 | Gold for every 1 | Synergy activated. | Orange Cards
- **`GoGoCards\Orange_Cards\K-007.png`** (1019x442): All | Cppygat | Gain 6 Gold and an Enhance & | Duplicate Device. Use it to | enhance the current | Equipment, then create 2
- **`GoGoCards\Orange_Cards\K-008.png`** (1019x442): All | Wea n Masteds.ßLessing | Obtain Weapon Master | Magic Crystal, War Axe, | and Lapu-Lapu. | Orange Cards
- **`GoGoCards\Orange_Cards\K-009.png`** (1019x442): All | age_'s Blessing | Obtain Mage Magic | Crystal, Spellblade | Talisman, and Zhuxin. | Orange Cards
- **`GoGoCards\Orange_Cards\K-010.png`** (1019x442): All | Blessing | Obtain SPECTRE Magic | Crystal, Equipment | Chest, and Yi Sun-shin. | Orange Cards
- **`GoGoCards\Orange_Cards\K-011.png`** (1019x442): All | te d of FotVune+ | Gain 15 GOId and 30 Shield | of Fortune (consumed first). | After 2 round(s), any | remaining Shield of Fortune
- **`GoGoCards\Orange_Cards\K-012.png`** (1019x442): All | eltdown Armo I | When an ally dies, they | deal Magic DMG equal | to 28% of their Max HP | to surrounding
- **`GoGoCards\Orange_Cards\K-013.png`** (1019x442): All | Synergy Constellation | For each activated Synergy, | allies gain 2.5% Hybrid ATK | and HP. This bonus | increases by 50% upon
- **`GoGoCards\Orange_Cards\K-014.png`** (1019x442): All | 'Sing Festivi les+ | Gain 12 Gold immediately. | Afterward, gain 1 random | Hero(es) each round costing | (Commander Level - 5) Gold
- **`GoGoCards\Orange_Cards\K-015.png`** (1019x442): All | Lancelo 's Rower | Gain 2 Gold per round | upon reaching | Commander Lv.5. | Orange Cards
- **`GoGoCards\Orange_Cards\K-016.png`** (1019x442): All | Minotaur's Power | Select an Equipment to | enhance. Can be used 3 | time(s). Obtain random | Equipment x3.
- **`GoGoCards\Orange_Cards\K-017.png`** (1019x442): All | _ Lylia;s power | When the Commander | reaches Lv.6, receive a | 5-Gold Hero along with | 2 piece(s) of
- **`GoGoCards\Orange_Cards\K-018.png`** (1019x442): All | anwan's Rower | Have a 60% chance to | gain 1 Gold each time | you kill an enemy (Max | Gold: 40).
- **`GoGoCards\Orange_Cards\K-019.png`** (1019x442): All | Vale: Rower | Gain 1 free Hero | purchase(s) and 3 Gold | each time Commander | Level increases.
- **`GoGoCards\Orange_Cards\K-020.png`** (1019x442): All | umeverels Rowero | For the next 13 rounds, | 1 free Hero will appear | in Shop after | auto-refresh at the start
- **`GoGoCards\Orange_Cards\K-021.png`** (1019x442): All | Karina(s Rower | Gain 6 Gold. | Twinblades gain 40% | ATK Speed. | (Exclusive to
- **`GoGoCards\Orange_Cards\K-022.png`** (1019x442): All | -Gusionts Power | Gain 1 Role Magic | Crystal Chest and 3 | Gold. | Orange Cards
- **`GoGoCards\Orange_Cards\K-023.png`** (1019x442): All | Johnson;s newer | Open Johnson's Skill Shop to | pick a Johnny (3-Gold Hero) | with 2 random Synergies. All | future Johnnies in regular
- **`GoGoCards\Orange_Cards\K-024.png`** (1019x442): All | Immediately obtain | random 3-Gold Hero x 1, | then obtain the same | one at each round start, | up to 6 total.
- **`GoGoCards\Orange_Cards\K-025.png`** (1019x442): All | PoppU4Ld _upats Power | Gain 2 Gold when successfully | capturing a Hero. Gain 2 | Equipment Chest(s) after | capturing IO Hero(es) for the
- **`GoGoCards\Orange_Cards\K-026.png`** (1019x442): All | Alucar_dts Rower | Obtain Demonic Altar | (containing 6 Rewards). In | Rounds 1-2, II-z-äfia-m-2, | you can discard 1 reward
- **`GoGoCards\Orange_Cards\K-027.png`** (1019x442): All | Angela's Power | Select an ally to protect. The | selected Hero gains 35% Skill | DMG Increase and restores | 20% Mana after casting a skill.
- **`GoGoCards\Orange_Cards\K-028.png`** (1019x442): DMG Increase and restores | Mana after casting a skill. | When battle starts, protect I | additional Hero. | Odetteb Rpyqer | Select 1 Of 2 random

### Folder: `GoGoCards\Purple_Cards` (20 images)

- **`GoGoCards\Purple_Cards\K-029.png`** (1019x442): All | Customize Recruitment II | The chance of finding | 4-Gold Heroes in Shop | refreshes increases by 9%, | while the chances for 1-, 2-,
- **`GoGoCards\Purple_Cards\K-030.png`** (1019x442): All | Apex Weapons | Gain 4 Gold | immediately, and gain 2 | Equipment Chest(s) | when you reach Lv.8
- **`GoGoCards\Purple_Cards\K-031.png`** (1019x442): All | Adequate Stoc | Obtain a free Shop | refresh at the start of | each round. | Orange Cards
- **`GoGoCards\Purple_Cards\K-032.png`** (1019x442): All | Total Domination | Obtain Dominance Ice. | Allies with it restore | 50% more Mana when | hit.
- **`GoGoCards\Purple_Cards\K-033.png`** (1019x442): All | Blood Claw | Obtain Haas' Claws. | Allies equipped with it | gain 10% extra Physical | ATK and Lifesteal.
- **`GoGoCards\Purple_Cards\K-034.png`** (1019x442): All | Pas de Deux | When two identical Heroes | are deployed, they gain 40% | Hybrid ATK and HP. | When a Hero reaches 3-Star,
- **`GoGoCards\Purple_Cards\K-035.png`** (1019x442): All | Fast rom ton | The next Hero you | purchase costs no Gold | and is instantly | upgraded to 2-Star.
- **`GoGoCards\Purple_Cards\K-036.png`** (1019x442): All | u y Loaded | When battle starts, | every ally equipped with | 3 piece(s) Of Equipment | gains 20% extra DMG.
- **`GoGoCards\Purple_Cards\K-037.png`** (1019x442): All | ogue Mercena | Obtain a random 4-Gold | Hero. This Hero gains | 25% extra DMG and | 1000 HP permanently.
- **`GoGoCards\Purple_Cards\K-038.png`** (1019x442): All | ' mensional S | For each 1 tile(s) | between an allied Hero | and their target, | increase DMG dealt to
- **`GoGoCards\Purple_Cards\K-039.png`** (1019x442): All | Transmutation | After 5 round(s), this | Go Go Card upgrades | into a random | Orange-Quality Card.
- **`GoGoCards\Purple_Cards\K-040.png`** (1019x442): All | irl of Carnage | Weapon Masters deal | Physical DMG equal to 130% | of their total Physical ATK | to nearby enemies with each
- **`GoGoCards\Purple_Cards\K-041.png`** (1019x442): All | ari ical Spellcra | Mages' skills have a | 70% chance to deal | 150% DMG. | Orange Cards
- **`GoGoCards\Purple_Cards\K-042.png`** (1019x442): All | ntamed Soul | When your Hero's HP | first drops below 60%, | gain 60% ATK Speed | for 8s.
- **`GoGoCards\Purple_Cards\K-043.png`** (1019x442): All | Dauntless' Badge | Obtain Dauntless Magic | Crystal and Lapu-Lapu. | Orange Cards | Purple Cards
- **`GoGoCards\Purple_Cards\K-044.png`** (1019x442): All | Swiftblade's Badge | Obtain Swiftblade | Magic Crystal and Yi | Sun-shin. | Orange Cards
- **`GoGoCards\Purple_Cards\K-045.png`** (1019x442): All | FAIRY TAIL's Badge | Obtain FAIRY TAIL | Magic Crystal and | Juvia. | Orange Cards
- **`GoGoCards\Purple_Cards\K-046.png`** (1019x442): All | Titan Uplink | When battle starts, the | Hero on the Mech | Platform gains 10% of | other Titan Heroes' base
- **`GoGoCards\Purple_Cards\K-047.png`** (1019x442): All | Cyclone Sigil | Obtain a 3-Star Vale and | enhance your Vale's | skill and attributes. | Orange Cards
- **`GoGoCards\Purple_Cards\K-048.png`** (1019x442): Tidal Crush | Obtain a 3-Star Grock | and enhance your | Grock's skill and | attributes. | Steel Cyclone

### Folder: `Items` (121 images)

- **`Items\K-048.png`** (1026x623): All | • Hybrid ATK | Skywrath | Spear | Lightstick | Regular
- **`Items\K-049.png`** (1026x623): All | • Hybrid ATK | Skywrath | Spear | Lightstick | Regular
- **`Items\K-050.png`** (1026x623): All | • Hybrid ATK | Skywrath | Spear | Lightstick | Regular
- **`Items\K-051.png`** (1026x623): All | • Hybrid ATK | Skywrath | Spear | Lightstick | Regular
- **`Items\K-052.png`** (1026x623): All | • Hybrid ATK | Skywrath | Spear | Lightstick | Regular
- **`Items\K-053.png`** (1026x623): All | • Hybrid ATK | Skywrath | Spear | Lightstick | Regular
- **`Items\K-054.png`** (1026x623): All | • Hybrid ATK | Skywrath | Spear | Lightstick | Regular
- **`Items\K-055.png`** (1026x623): All | • Hybrid ATK | Skywrath | Spear | Lightstick | Regular
- **`Items\K-056.png`** (1026x623): All | • Hybrid ATK | Skywrath | S ear | Lightstick | Regular
- **`Items\K-057.png`** (1026x623): All | • Hybrid ATK | Skywrath | S ear | Lightstick | Regular
- **`Items\K-058.png`** (1026x623): All | Defense | Crimson | Cloak | Regular | Raging Cloak
- **`Items\K-059.png`** (1026x623): All | Defense | Crimson | Cloak | Regular | Raging Cloak
- **`Items\K-060.png`** (1026x623): All | Defense | Crimson | Cloak | Regular | Raging Cloak
- **`Items\K-061.png`** (1026x623): All | Defense | Crimson | Cloak | Regular | Raging Cloak
- **`Items\K-062.png`** (1026x623): All | Defense | Crimson | Cloak | Regular | Raging Cloak
- **`Items\K-063.png`** (1026x623): All | Defense | Crimson | Cloak | Regular | Raging Cloak
- **`Items\K-064.png`** (1026x623): All | Defense | Crimson | Cloak | Regular | Raging Cloak
- **`Items\K-065.png`** (1026x623): All | Defense | Crimson | Cloak | Regular | Raging Cloak
- **`Items\K-066.png`** (1026x623): All | Defense | Crimson | Cloak | Regular | Raging Cloak
- **`Items\K-067.png`** (1026x623): All | Defense | Crimson | Cloak | Regular | Raging Cloak
- **`Items\K-068.png`** (1026x623): All | Defense | Crimson | Cloak | Regular | Raging Cloak
- **`Items\K-069.png`** (1026x623): All | Defense | Crimson | Cloak | Regular | Raging Cloak
- **`Items\K-070.png`** (1026x623): All | Defense | Crimson | Cloak | Regular | Raging Cloak
- **`Items\K-071.png`** (1026x623): All | Defense | Crimson | Cloak | Regular | Raging Cloak
- **`Items\K-072.png`** (1026x623): All | Defense | Crimson | Cloak | Regular | Raging Cloak
- **`Items\K-073.png`** (1026x623): All | Defense | Crimson | Cloak | Regular | Raging Cloak
- **`Items\K-074.png`** (1026x623): All | Defense | Crimson | Cloak | Regular | Raging Cloak
- **`Items\K-075.png`** (1026x623): All | Defense | Crimson | Cloak | Regular | Raging Cloak
- **`Items\K-076.png`** (1026x623): All | Lunar | Longbow | Shadow | Twinblades | Plunderer's
- **`Items\K-077.png`** (1026x623): All | Longbow | Shadow | Twinblades | Plunderer's | Claw
- **`Items\K-078.png`** (1026x623): All | Lunar | Longbow | Shadow | Twinblades | Plunderer's
- **`Items\K-079.png`** (1026x623): All | Longbow | Shadow | Twinblades | Plunderer's | Claw
- **`Items\K-080.png`** (1026x623): All | Shadow | Twinblades | Plunderer's | Claw | Regular
- **`Items\K-081.png`** (1026x623): All | Shadow | Twinblades | Plunderer's | Claw | Regular
- **`Items\K-082.png`** (1026x623): All | Shadow | Twinblades | Plunderer's | Claw | Regular
- **`Items\K-083.png`** (1026x623): All | Shadow | Twinblades | Plunderer's | Claw | Regular
- **`Items\K-084.png`** (1026x623): All | Consumable | Regular | Magic Crystal | Synergy Exclusive | Commander
- **`Items\K-085.png`** (1026x623): All | Consumable | Regular | Magic Crystal | Synergy Exclusive | Commander
- **`Items\K-086.png`** (1026x623): All | Consumable | Regular | Magic Crystal | Synergy Exclusive | Commander
- **`Items\K-087.png`** (1026x623): All | Consumable | Regular | Magic Crystal | Synergy Exclusive | Commander
- **`Items\K-089.png`** (1115x613): Natsu | Synergy | Recommended Equipment | Fire Dragon's Roar | Hero Details | Star Level
- **`Items\K-090.png`** (1115x613): Jawhead | Synergy | Recommended Equipment | Ejector | Hero Details | Star Level
- **`Items\K-091.png`** (1115x613): Kupa | Synergy | oo | Recommended Equipment | Rending Bite | Hero Details
- **`Items\K-092.png`** (1115x613): Masha | Synergy | Recommended Equipment | Thunderclap | Hero Details | Star Level
- **`Items\K-093.png`** (1115x613): Hero Details | Aldous | Synergy | Recommended Equipment | Contract: Soul Steal | Aldous unleashes his inner energy to strengthen his next Basic
- **`Items\K-094.png`** (1115x613): Yu Zhong | Synergy | Recommended Equipment | cees | Soul Grip | Hero Details
- **`Items\K-095.png`** (1115x613): Hylos | Synergy | Recommended Equipment | Law and Order | Hero Details | Star Level
- **`Items\K-096.png`** (1115x613): Grock | Synergy | Recommended Equipment | Bastion of Stone | Grock attacks his current target, dealing (+325% Total Physical | AT K) Physical DMG and gaining a Shield equal to 10% of his Max
- **`Items\K-097.png`** (1115x613): Hero Details | Atlas | Synergy | oo | Recommended Equipment | Annihilate
- **`Items\K-098.png`** (1115x613): Barbiel | Synergy | Recommended Equipment | Quaking Stomp | Hero Details | Star Level
- **`Items\K-099.png`** (1115x613): Hero Details | Edith | Synergy | Recommended Equipment | Onward | Edith knocks enemies in a large area in front of her airborne for
- **`Items\K-100.png`** (1115x613): Terizla | Synergy | Recommended Equipment | Penalty Zone | Hero Details | Star Level
- **`Items\K-101.png`** (1115x613): Balmond | Synergy | Recommended Equipment | Lethal Counter | Hero Details | Star Level
- **`Items\K-102.png`** (1115x613): Hero Details | Johnson | Synergy | Recommended Equipment | Impact Wrench | Johnson throws his Impact Wrench at his current target, dealing
- **`Items\K-103.png`** (1115x613): Hero Details | Hilda | Synergy | oo | Recommended Equipment | Power of Wildness
- **`Items\K-104.png`** (1115x613): Hero Details | Lolita | Synergy | Recommended Equipment | Noumenon Blast | Lolita begins charging. Upon completion, she slams the ground,
- **`Items\K-105.png`** (1115x613): Uranus | Synergy | Recommended Equipment | Energy Awakening | Hero Details | Star Level
- **`Items\K-106.png`** (1115x613): Lapu-Lapu | Synergy | Recommended Equipment | Justice Blades | Hero Details | Star Level
- **`Items\K-107.png`** (1115x613): Hero Details | NV' Argus | Synergy | Recommended Equipment | eeoe | Warmonger
- **`Items\K-108.png`** (1115x613): Thamuz | Synergy | Recommended Equipment | eeoe | Cauterant Inferno | Thamuz leaps to the area with the most enemies within a 7x7
- **`Items\K-109.png`** (1115x613): Hero Details | Erza | Synergy | Recommended Equipment | Heaven's Wheel Armor | Erza becomes briefly untargetable and changes into her Heaven's
- **`Items\K-110.png`** (1115x613): Hero Details | Leomord | Synergy | Recommended Equipment | eeeo | Momentum
- **`Items\K-111.png`** (1115x613): Hero Details | Cici | Synergy | Recommended Equipment | Yo-Yo Blitz | Cici attacks the nearest enemy 2 time(s) with Yoyo, dealing
- **`Items\K-112.png`** (1115x613): Melissa | Synergy | Recommended Equipment | Dees | Eyes on You! | Hero Details
- **`Items\K-113.png`** (1115x613): Bruno | Synergy | Recommended Equipment | eoeø | Volley Shot | Hero Details
- **`Items\K-114.png`** (1115x613): Wendy | Synergy | Recommended Equipment | soeø | Sky Dragon's Roar | Hero Details
- **`Items\K-115.png`** (1115x613): Hero Details | Irithel | Synergy | Recommended Equipment | oese | Heavy Crossbow
- **`Items\K-116.png`** (1115x613): Miya | Synergy | Recommended Equipment | soeø | Moon Blessing | Miya increases her ATK Speed by 35% for 5s.
- **`Items\K-117.png`** (1115x613): Hero Details | Kimmy | Synergy | Recommended Equipment | Traction Pulse | Kimmy charges and fires a Traction Pulse that explodes upon
- **`Items\K-118.png`** (1115x613): Hero Details | Selena | Synergy | Recommended Equipment | Abyssal Trap | Selena summons an Abyssal Devil to bite the target, dealing
- **`Items\K-119.png`** (1115x613): Hero Details | Juvia | Synergy | Recommended Equipment | Water Magic | Juvia summons a stream of water to strike the target, dealing
- **`Items\K-120.png`** (1115x613): Hero Details | Mathilda | Synergy | oo | Recommended Equipment | neeo
- **`Items\K-121.png`** (1115x613): Hero Details | V alir | Synergy | Recommended Equipment | Burst Fireball | Valir fires a Burst Fireball at the enemy with the most nearby
- **`Items\K-122.png`** (1115x613): Hero Details | Nana | Synergy | Recommended Equipment | Magic Boomerang | Nana hurls her Magic Boomerang, dealing (+300% Total Magic
- **`Items\K-123.png`** (1115x613): Hero Details | Eudora | Synergy | Recommended Equipment | Thunder's Wrath | Eudora calls down a blast of lightning on the target area, dealing
- **`Items\K-124.png`** (1035x612): All | Physical | Regular | Magic Crystal | Synergy Exclusive | Commander
- **`Items\K-125.png`** (1035x612): All | Physical | Demon | Hunter Sword | Berserker's | Fury
- **`Items\K-126.png`** (1035x612): All | Physical | Demon | Hunter Sword | Berserker's | Fury
- **`Items\K-127.png`** (1035x612): All | Physical | Demon | Hunter Sword | Berserker's | Fury
- **`Items\K-128.png`** (1035x612): All | Physical | Demon | Hunter Sword | Berserker's | Haas' Claws
- **`Items\K-129.png`** (1035x612): All | Physical | Demon | Hunter Sword | Berserker's | Haas' Claws
- **`Items\K-130.png`** (1035x612): All | Physical | Demon | Hunter Sword | Berserker's | Haas' Claws
- **`Items\K-131.png`** (1035x612): All | Physical | Demon | Hunter Sword | Berserker's | Haas' Claws
- **`Items\K-132.png`** (1035x612): All | Physical | Regular | Magic Crystal | Synergy Exclusive | Commander
- **`Items\K-133.png`** (1035x612): All | Physical | Regular | Magic Crystal | Synergy Exclusive | Commander
- **`Items\K-134.png`** (1035x612): Hunter Sword | Berserker's | Fury | Magic | All | Physical
- **`Items\K-135.png`** (1035x612): Hunter Sword | Berserker's | Fury | Magic | All | Physical
- **`Items\K-136.png`** (1035x612): All | Physical | Regular | Magic Crystal | Synergy Exclusive | Commander
- **`Items\K-137.png`** (1035x612): All | Physical | Regular | Magic Crystal | Synergy Exclusive | Commander
- **`Items\K-138.png`** (1035x612): All | @ Magic | Divine Glaive | Defense | Blade Armor | Regular
- **`Items\K-139.png`** (1035x612): All | @ Magic | Divine Glaive | Defense | Blade Armor | Regular
- **`Items\K-140.png`** (1035x613): All | @ Magic | Divine Glaive | Defense | Blade Armor | Regular
- **`Items\K-141.png`** (1035x613): All | @ Magic | Divine Glaive | Defense | Blade Armor | Regular
- **`Items\K-142.png`** (1035x613): All | @ Magic | (S | Divine Glaive | Defense | Blade Armor
- **`Items\K-143.png`** (1035x613): All | @ Magic | (S | Divine Glaive | Defense | Blade Armor
- **`Items\K-144.png`** (1035x613): All | @ Magic | (S | Divine Glaive | Defense | Blade Armor
- **`Items\K-145.png`** (1035x613): All | @ Magic | (S | Divine Glaive | Defense | Blade Armor
- **`Items\K-146.png`** (1035x613): All | Defense | Blade Armor | Oracle | -e | Raging Cloak
- **`Items\K-147.png`** (1035x613): All | Defense | Blade Armor | Oracle | -e | Raging Cloak
- **`Items\K-148.png`** (1035x613): All | Defense | Blade Armor | Oracle | -e | Raging Cloak
- **`Items\K-149.png`** (1035x613): All | Defense | Blade Armor | Oracle | -e | Raging Cloak
- **`Items\K-150.png`** (1035x613): All | Defense | Blade Armor | Oracle | -e | Raging Cloak
- **`Items\K-151.png`** (1035x613): All | Defense | Blade Armor | Oracle | -e | Raging Cloak
- **`Items\K-152.png`** (1035x613): All | Defense | Blade Armor | Oracle | -e | Raging Cloak
- **`Items\K-153.png`** (1035x613): All | Defense | Blade Armor | Oracle | -e | Raging Cloak
- **`Items\K-154.png`** (1035x613): All | Defense | Blade Armor | Oracle | -e | Raging Cloak
- **`Items\K-155.png`** (1035x613): All | Defense | Blade Armor | Oracle | -e | Raging Cloak
- **`Items\K-156.png`** (1035x613): All | Defense | Blade Armor | Oracle | -e | Raging Cloak
- **`Items\K-157.png`** (1035x613): All | Defense | Blade Armor | Oracle | -e | Raging Cloak
- **`Items\K-158.png`** (1035x613): All | Defense | Blade Armor | Oracle | -e | Raging Cloak
- **`Items\K-159.png`** (1035x613): All | Defense | Blade Armor | Oracle | -e | Raging Cloak
- **`Items\K-160.png`** (1035x613): All | Hybrid ATK | Regular | Magic Crystal | Synergy Exclusive | Commander
- **`Items\K-161.png`** (1035x613): All | Hybrid ATK | Regular | Magic Crystal | Synergy Exclusive | Commander
- **`Items\K-162.png`** (1035x613): All | Hybrid ATK | Regular | Magic Crystal | Synergy Exclusive | Commander
- **`Items\K-163.png`** (1035x613): All | Hybrid ATK | Regular | Magic Crystal | Synergy Exclusive | Commander
- **`Items\K-164.png`** (1035x613): All | Hybrid ATK | Regular | Magic Crystal | Synergy Exclusive | Commander
- **`Items\K-165.png`** (1035x613): All | Hybrid ATK | Regular | Magic Crystal | Synergy Exclusive | Commander
- **`Items\K-166.png`** (1035x613): All | Hybrid ATK | Regular | Magic Crystal | Synergy Exclusive | Commander
- **`Items\K-167.png`** (1035x613): All | Hybrid ATK | Regular | Magic Crystal | Synergy Exclusive | Commander
- **`Items\K-168.png`** (1035x613): All | Hybrid ATK | Regular | Magic Crystal | Synergy Exclusive | Commander
- **`Items\K-169.png`** (1035x613): All | Hybrid ATK | Regular | Magic Crystal | Synergy Exclusive | Commander

### Folder: `Synergy` (24 images)

- **`Synergy\Faction (1).png`** (1124x618): Synergy Guide | Shadeweaver | When battle starts, fierce winds sweep across the battlefield from the last tile of each column where | Shadeweaver Heroes are placed, granting ATK Speed to allies and knocking enemies in their path airborne | for Is. | Lite
- **`Synergy\Faction (10).png`** (1124x618): Synergy Guide | Starbelle | @ Hybrid DEF Gained by Starbelles and Fans | 100 | 200 | 350 *(contains icon/symbol placeholders -> numeric thresholds UNREADABLE / VERIFY_MANUALLY)*
- **`Synergy\Faction (11).png`** (1124x618): Synergy Guide | Dragonslayer | Dragonslayers gain X Hvbrid A TK. At the start of each round and after participating in a kill, they gain | Draqon Soul's Power. Each stack of grants a Shield based on the Dragonslayer's Max HP and increases | X. At the start of each match, a 5-Gold Hero and a I-Gold Hero are randomly selected from all Heroes to gain | the Dragonslayer Synergy. *(contains icon/symbol placeholders -> numeric thresholds UNREADABLE / VERIFY_MANUALLY)*
- **`Synergy\Faction (12).png`** (1124x618): Synergy Guide | Mistbender | When a Mistbender casts a skill, O Spirit Sand is generated in the Shop (Storage Limit: 99, up to 60 per round). | Tap to open the O Shop and buy items. | Lite | O Spirit Sand Gained per Skill Cast *(contains icon/symbol placeholders -> numeric thresholds UNREADABLE / VERIFY_MANUALLY)*
- **`Synergy\Faction (13).png`** (1124x618): Synergy Guide | Dawnbringer | Obtain 1 -W Dawnbrinqer Equipment each time Synergy Count reaches 2, 4, or 6. Dawnbrinqer Equipment grows | stronger by gaining Enhancement stacks. When Synergy Count reaches 4 or 6, newly obtained Dawnbrinqer | Equipment gains extra Enhancement stacks. | Total Dawnbringer Equipment Count
- **`Synergy\Faction (14).png`** (1124x618): Synergy Guide | Dawnbringer | Total Dawnbringer Equipment Count | Enhancement Stacks on New Dawnbringer | Equipment | 9 *(contains icon/symbol placeholders -> numeric thresholds UNREADABLE / VERIFY_MANUALLY)*
- **`Synergy\Faction (2).png`** (1124x618): Synergy Guide | Titan | Generate a Mech Platform in the Battle Area on which a Titan Hero can be placed. At the start of battle, the | placed Titan Hero transforms into a Super Mecha. Titan Heroes gain DMG Increase. The Super Mecha gains | DMG Increase and DMG Reduction. At the start of battle, Titan Heroes enhance the Super Mecha. | DMG Increase for Titan *(contains icon/symbol placeholders -> numeric thresholds UNREADABLE / VERIFY_MANUALLY)*
- **`Synergy\Faction (3).png`** (1124x618): Synergy Guide | Echomancer | reaches 100, Chrono Wanderer enters battle. The first time it reaches 300 1 600 1 999, gain Staqe Rewards. Each | point of grants all Echomancers and Chrono Wanderer 0.03% Skill DMG Increase and 0.03% HP. | Echo Energy Gained at the End of Battle | 22 Y *(contains icon/symbol placeholders -> numeric thresholds UNREADABLE / VERIFY_MANUALLY)*
- **`Synergy\Faction (4).png`** (1124x618): Synergy Guide | FAIRY TAIL | FAIRY TAIL Heroes apply their Elemental Mark to enemies when dealing DMG. Each type of can only be | applied once to the same enemy. The maximum number of different Y on an enemy increases with the Synergy | count. FAIRY TAIL Heroes' Skill DMG triggers additional elemental effects based on the number of on the | enemy. When a marked enemy falls, their transfer to enemies without those types of Y. FAIRY TAIL Heroes *(contains icon/symbol placeholders -> numeric thresholds UNREADABLE / VERIFY_MANUALLY)*
- **`Synergy\Faction (5).png`** (1124x618): FAIRY TAIL | Max Elemental Marks per | Enemy | Synergy Guide | DMG Increase for FAIRY | TAIL Heroes *(contains icon/symbol placeholders -> numeric thresholds UNREADABLE / VERIFY_MANUALLY)*
- **`Synergy\Faction (6).png`** (1124x618): Synergy Guide | SPECTRE | The first time you obtain a 2-Star SPECTRE Hero, receive a higher-cost SPECTRE Hero. SPECTRE Heroes gain | DMG Increase. | Eligible SPECTRE Hero Costs | for First-Time 2-Star *(contains icon/symbol placeholders -> numeric thresholds UNREADABLE / VERIFY_MANUALLY)*
- **`Synergy\Faction (7).png`** (1124x618): SPECTRE | Eligible SPECTRE Hero Costs | for First-Time 2-Star | Acquisitions | 1 -Gold or 2-Gold | 3-Gold or 4-Gold *(contains icon/symbol placeholders -> numeric thresholds UNREADABLE / VERIFY_MANUALLY)*
- **`Synergy\Faction (8).png`** (1124x618): Synergy Guide | Frostrider | Deploy Riders and pair them with Mounts. At the start of battle, each Rider gains 80% of their paired Mount's | HP and a portion of that Mount's X Hvbrid ATK. Each Rider's skills are enhanced according to their paired | Mount (Leo, Barbiel, or KU.Q2). Frostriders gain ATK Speed. | ATK Speed Gained by Frostriders *(contains icon/symbol placeholders -> numeric thresholds UNREADABLE / VERIFY_MANUALLY)*
- **`Synergy\Faction (9).png`** (1124x618): Synergy Guide | Starbelle | Obtain special Equipment Liqhtstick. The Hero equipped with it becomes a Fan. When battle starts, Starbelles | and the Fan gain @ Hvbrid DEF. The Fan also cheers for Starbelles, providing bonuses to Starbelles and | themselves based on the higher of the Fan's X Hvbrid ATK values. | Hybrid DEF Gained by Starbelles and Fans *(contains icon/symbol placeholders -> numeric thresholds UNREADABLE / VERIFY_MANUALLY)*
- **`Synergy\Role (1).png`** (1124x618): Synergy Guide | 900 | Obtain a random Hero from the Shop at the start of each round. | Hero Obtained | 1 random Hero(es) with the lowest Gold cost | 1 random Hero(es) *(contains icon/symbol placeholders -> numeric thresholds UNREADABLE / VERIFY_MANUALLY)*
- **`Synergy\Role (10).png`** (1124x618): Synergy Guide | Phasewarper | eoe | Phasewarpers gain DMG Increase. The first time their HP drops below 30%, they warp to a safe location | and restore | Lite
- **`Synergy\Role (2).png`** (1124x618): Synergy Guide | Bruiser | Bruisers gain Basic ATK DMG Increase, and their Basic and Enhanced Basic ATKs have a chance to hit | twice. | Basic ATK DMG Increase for Bruisers | 150/Ä+
- **`Synergy\Role (3).png`** (1124x618): Synergy Guide | V Defender | oseoeo | All allies gain @ Hvbrid DEF. Defenders gain extra O, and this bonus is doubled in the first 20s. | Hybrid DEF Gained by All Allies | 60 *(contains icon/symbol placeholders -> numeric thresholds UNREADABLE / VERIFY_MANUALLY)*
- **`Synergy\Role (4).png`** (1124x618): Synergy Guide | Dauntless | All allies gain Shield. Dauntless Heroes gain extra Shield. | Shield for All Allies (Based on Max HP) | 50/0* | 100/0*
- **`Synergy\Role (5).png`** (1124x618): Synergy Guide | Weapon Master | All allies gain Hvbrid Lifesteal. Weapon Masters gain extra X• and k Phvsical ATK. | 2 | 4 | 6) *(contains icon/symbol placeholders -> numeric thresholds UNREADABLE / VERIFY_MANUALLY)*
- **`Synergy\Role (6).png`** (1124x618): Synergy Guide | Deadeye | All allies gain Crit Chance. Deadeyes gain extra and L?' Crit DMG. | Crit Chance Gained by All | Allies | 10%
- **`Synergy\Role (7).png`** (1124x618): Synergy Guide | Stargazer | All allies gain Mana per second. Stargazers gain extra b. | Mana Gained per Second by All Allies | Lite | Extra Mana Gained per Second by Stargazers *(contains icon/symbol placeholders -> numeric thresholds UNREADABLE / VERIFY_MANUALLY)*
- **`Synergy\Role (8).png`** (1124x618): Synergy Guide | Swiftblade | All allies gain Hvbrid Penetration. Swiftblades gain extra W. | Hybrid Penetration Gained by All Allies | 100 | 150
- **`Synergy\Role (9).png`** (1124x618): Synergy Guide | Mage | All allies gain P Maqic A TK. Mages gain extra P. | Magic ATK Gained by All Allies | 100/0' | 200/0'

### Folder: `Unit_stats` (35 images)

- **`Unit_stats\K-014.png`** (1014x623): All | Basic | Inspire — | Burning Will | Aegis — Ember | Fortress
- **`Unit_stats\K-015.png`** (1014x623): All | Basic | Inspire — | Burning Will | Aegis — Ember | Fortress
- **`Unit_stats\K-016.png`** (1014x623): All | Basic | Inspire — | Burning Will | Aegis — Ember | Fortress
- **`Unit_stats\K-017.png`** (1014x623): All | Basic | Inspire — | Burning Will | Aegis — Ember | Fortress
- **`Unit_stats\K-018.png`** (1014x623): All | Basic | Inspire — | Burning Will | Aegis — Ember | Fortress
- **`Unit_stats\K-019.png`** (1014x623): All | Basic | Inspire — | Burning Will | Aegis — Ember | Fortress
- **`Unit_stats\K-020.png`** (1014x623): All | Basic | Inspire — | Burning Will | Aegis — Ember | Fortress
- **`Unit_stats\K-021.png`** (1014x623): All | Basic | Inspire — | Burning Will | Aegis — Ember | Fortress
- **`Unit_stats\K-022.png`** (1014x623): All | Basic | Inspire — | Burning Will | Aegis — Ember | Fortress
- **`Unit_stats\K-023.png`** (1014x623): All | Basic | Inspire — | Burning Will | Aegis — Ember | Fortress
- **`Unit_stats\K-024.png`** (1014x623): All | Basic | Inspire — | Burning Will | Aegis — Ember | Fortress
- **`Unit_stats\K-025.png`** (1014x623): All | Basic | Inspire — | Burning Will | Aegis — Ember | Fortress
- **`Unit_stats\K-026.png`** (1014x623): All | Basic | Inspire — | Burning Will | Aegis — Ember | Fortress
- **`Unit_stats\K-027.png`** (1014x623): All | Basic | Inspire — | Burning Will | Aegis — Ember | Fortress
- **`Unit_stats\K-028.png`** (1014x623): All | Basic | Inspire — | Burning Will | Aegis — Ember | Fortress
- **`Unit_stats\K-029.png`** (1014x623): All | Basic | Inspire — | Burning Will | Aegis — Ember | Fortress
- **`Unit_stats\K-030.png`** (1014x623): All | Basic | Inspire — | Burning Will | Aegis — Ember | Fortress
- **`Unit_stats\K-031.png`** (1014x623): All | Basic | Inspire — | Burning Will | Aegis — Ember | Fortress
- **`Unit_stats\K-032.png`** (1026x623): All | Unique | Bruiser Magic | Crystal | Deadeye | Magic Crystal
- **`Unit_stats\K-033.png`** (1026x623): All | Unique | 0) | Bruiser Magic | Crystal | Deadeye
- **`Unit_stats\K-034.png`** (1026x623): All | Unique | Bruiser Magic | Crystal | Deadeye | Magic Crystal
- **`Unit_stats\K-035.png`** (1026x623): All | Unique | Bruiser Magic | Crystal | Deadeye | Magic Crystal
- **`Unit_stats\K-036.png`** (1026x623): All | Unique | Bruiser Magic | C stal | Deadeye | Magic Crystal
- **`Unit_stats\K-037.png`** (1026x623): All | Unique | Bruiser Magic | Crystal | Deadeye | Magic Crystal
- **`Unit_stats\K-038.png`** (1026x623): All | Unique | Bruiser Magic | Crystal | Deadeye | Magic Crystal
- **`Unit_stats\K-039.png`** (1026x623): All | Unique | Bruiser Magic | Crystal | Deadeye | Magic Crystal
- **`Unit_stats\K-040.png`** (1026x623): All | Unique | Bruiser Magic | Crystal | Deadeye | Magic Crystal
- **`Unit_stats\K-041.png`** (1026x623): All | Unique | Bruiser Magic | Crystal | Deadeye | Magic Crystal
- **`Unit_stats\K-042.png`** (1026x623): All | Unique | Bruiser Magic | Crystal | Deadeye | Magic Crystal
- **`Unit_stats\K-043.png`** (1026x623): All | Unique | Bruiser Magic | Crystal | Deadeye | Magic Crystal
- **`Unit_stats\K-044.png`** (1026x623): All | Bruiser Magic | Crystal | Deadeye | Magic Crystal | Echomancer
- **`Unit_stats\K-045.png`** (1026x623): All | Bruiser Magic | Crystal | Deadeye | Magic Crystal | Echomancer
- **`Unit_stats\K-046.png`** (1026x623): All | Bruiser Magic | Crystal | Deadeye | Magic Crystal | Echomancer
- **`Unit_stats\K-047.png`** (1026x623): All | Bruiser Magic | Crystal | Deadeye | Magic Crystal | Echomancer
- **`Unit_stats\K-088.png`** (1026x623): Faction | Role | (0) | Bruiser | Defender | Dauntless *(Faction×Role hero portrait matrix; unit stats not shown -> UNREADABLE / VERIFY_MANUALLY)*

---

## 3. Hero_DB.py, Hero_Images & Templates_Captured

- **`Hero_DB.py`**: Loaded **53** heroes (`1-Gold`: 8, `2-Gold`: 11, `3-Gold`: 12, `4-Gold`: 12, `5-Gold`: 9, `7-Gold`: 1 [`Alpha`]).
  - Contains exact hero names, `gold` cost, `role` codes (`MM`, `Mage`, `Bruser`, `Swift`, `Scav`, `Daunt`, `Defend`, `Weapon`, `Gazer`, `Phase`), and `faction` codes (`Fairy`, `Echo`, `Dragon`, `Spec`, `Frost`, `Dawn`, `Mist`, `Mecha`, `Star`, `Shade`).
  - **Not in `Hero_DB.py` (`UNREADABLE / VERIFY_MANUALLY`):** `base_hp`, `base_atk`, `attack_speed`, `attack_range`, and 7-Gold pool size for `Alpha`.
- **`Hero_Images`**: **250** `.png` hero icon templates (including `S3`, `S4`, `S7` subfolders).
- **`Templates_Captured`**: **26** `.png` templates (20 synergy icons + 6 UI icons: `Free.png`, `Free2.png`, `Free_flower.png`, `free_refresh.png`, `item.png`, `Refresh1.png`).
