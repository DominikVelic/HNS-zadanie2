# Hlboké neurónové siete 2026 – Zadanie č. 2

**Detekcia defektov podložiek: YOLOv8 (bez a s augmentáciou) vs. Faster R-CNN**

## 1. Cieľ

Natrénovať detektor YOLO, ktorý na snímkach podložiek deteguje 4 typy defektov:

| Trieda | Defekt |
|---|---|
| `circular_cavity` | jamka |
| `scratch` | šrabanec |
| `burr` | zárez |
| `excess_material` | prevýšenie materiálu |

Podľa zadania sa YOLO trénuje **bez augmentácie a s augmentáciou**, aby bol vidieť vplyv augmentácie. Na porovnanie sa s rovnakými spoločnými hyperparametrami trénuje **Faster R-CNN**. Pre obe siete sa vyhodnocujú Precision, Recall a mAP50 na validačných a testovacích dátach, priebehy učenia a precision-recall krivky.

## 2. Dataset

Dataset `tp26_detection` (Roboflow, export vo formáte YOLO) je už rozdelený na trénovaciu, validačnú a testovaciu časť. Všetky obrazy majú rozmer **512 × 512**.

| Časť | Obrazy | z toho bez defektu (`good`) | burr | circular_cavity | excess_material | scratch |
|---|---|---|---|---|---|---|
| train | 315 | 135 | 113 | 87 | 44 | 73 |
| valid | 104 | 46 | 36 | 24 | 15 | 28 |
| test | 111 | 46 | 34 | 30 | 16 | 30 |

Čísla pri triedach sú počty označených objektov (bounding boxov). Približne 43 % obrazov tvoria podložky bez defektu, ktoré majú prázdny súbor s anotáciami. Detektor sa na nich učí, že pri bežnom povrchu podložky nemá hlásiť nič. Najmenej zastúpená trieda je `excess_material` (44 objektov v trénovacej množine), čo sa prejavuje aj na výsledkoch (pozri kap. 6).

## 3. Implementácia

Kód je v balíku `src/zadanie2/`:

| Súbor | Obsah |
|---|---|
| `config.py` | cesty, názvy tried a spoločné hyperparametre |
| `yolo.py` | trénovanie YOLOv8s bez a s augmentáciou (knižnica ultralytics) |
| `frcnn.py` | dataset, model Faster R-CNN, trénovacia slučka a vyhodnotenie (torchvision, torchmetrics) |
| `evaluate.py` | vyhodnotenie všetkých modelov na val a test, PR krivky, priebehy učenia, tabuľka metrík |

Spustenie:

```bash
uv run zadanie2            # všetko: yolo + frcnn + eval
uv run zadanie2 yolo       # len YOLO (bez aj s augmentáciou)
uv run zadanie2 frcnn      # len Faster R-CNN
uv run zadanie2 eval       # len vyhodnotenie
```

Výsledky sa ukladajú do `runs/`: `runs/yolov8s_noaug/`, `runs/yolov8s_aug/`, `runs/frcnn/` a `runs/eval/`.

### 3.1 Modely

- **YOLOv8s** (small, 11,1 M parametrov) predtrénovaný na COCO. Ide o jednostupňový (one-stage) detektor bez anchorov: z jedného prechodu sieťou priamo predikuje boxy a triedy.
- **Faster R-CNN ResNet-50 FPN v2** (torchvision, predtrénovaný na COCO). Ide o dvojstupňový (two-stage) detektor: Region Proposal Network najprv navrhne oblasti, potom ich hlava siete klasifikuje a spresní. Klasifikačná hlava je nahradená novou pre 4 triedy + pozadie. Vstupná veľkosť je nastavená na 512 (`min_size = max_size = 512`), pretože torchvision by inak obrázky zväčšoval na 800 px.

## 4. Hyperparametre

Rovnaké spoločné hyperparametre pre YOLO aj Faster R-CNN (`config.py`):

| Hyperparameter | Hodnota | Zdôvodnenie |
|---|---|---|
| Veľkosť modelu | YOLOv8s / ResNet-50 FPN | malý dataset (315 trénovacích obrazov), väčší YOLO model by sa rýchlo preučil; `s` je kompromis medzi presnosťou a rýchlosťou |
| Veľkosť obrazu | 512 | natívne rozlíšenie datasetu, bez straty detailov malých defektov |
| Veľkosť dávky (batch) | 8 | pamäť GPU (RTX 3060 Laptop, 6 GB): Faster R-CNN pri 512 × 512 a batchi 8 zaberá okolo 4 GB |
| Optimalizátor | SGD, momentum 0,937 | štandard pre ultralytics aj torchvision detekciu, stabilné pri fine-tuningu predtrénovaných váh (ultralytics navyše používa Nesterovovo momentum) |
| Počiatočný krok učenia `lr0` | 0,01 | odporúčaný v ultralytics; pre Faster R-CNN zodpovedá lineárnemu škálovaniu torchvision referencie (0,02 pre batch 16 → 0,01 pre batch 8) |
| Plán kroku učenia | lineárny pokles z `lr0` na `lr0 · 0,01` | rovnaký plán v oboch sieťach |
| Warmup | 3 epochy | postupný nábeh kroku učenia, aby náhodne inicializované hlavy nerozbili predtrénované váhy |
| Weight decay | 0,0005 | L2 regularizácia |
| Max. počet epoch | 100 | |
| Early stopping | 20 epoch bez zlepšenia | zastaví tréning, keď sa validačná metrika prestane zlepšovať; ukladá sa najlepší model (`best.pt`) |
| Seed | 42 | reprodukovateľnosť |

Kritérium early stoppingu sa mierne líši: ultralytics používa fitness = 0,1 · mAP50 + 0,9 · mAP50-95, pri Faster R-CNN sa sleduje validačné mAP50.

## 5. Augmentácia

YOLO sa trénuje dvakrát, s rovnakými hyperparametrami, líši sa iba augmentácia:

| Augmentácia | bez augmentácie | s augmentáciou |
|---|---|---|
| HSV (odtieň / sýtosť / jas) | 0 / 0 / 0 | 0,015 / 0,7 / 0,4 |
| Rotácia | 0° | ±15° |
| Posun / zmena mierky | 0 / 0 | 0,1 / 0,5 |
| Horizontálne / vertikálne prevrátenie | 0 / 0 | 0,5 / 0,5 |
| Mozaika (4 obrazy v jednom) | 0 | 1,0 (posledných 10 epoch vypnutá) |
| MixUp | 0 | 0,1 |

Podložky sú okrúhle, takže prevrátenie a rotácia nemenia význam anotácie. Augmentácia farby (HSV) pokrýva rozdielne osvetlenie a farbu podložiek v datasete (strieborné, žlté, tmavé).

Faster R-CNN sa trénuje s augmentáciou (`torchvision.transforms.v2`), ktorá zodpovedá YOLO behu s augmentáciou, okrem mozaiky a MixUp, ktoré torchvision nemá: horizontálne a vertikálne prevrátenie, `RandomAffine` (±15°, posun 10 %, mierka 0,5–1,5) a `ColorJitter`. Transformácie v2 posúvajú bounding boxy spolu s obrazom a boxy, ktoré vypadnú z obrazu, sa odstránia (`SanitizeBoundingBoxes`).

## 6. Výsledky

### 6.1 Priebehy učenia

**YOLOv8s bez augmentácie** (`runs/yolov8s_noaug/results.png`)

![YOLO bez augmentácie](runs/yolov8s_noaug/results.png)

Sieť sa učí veľmi rýchlo: mAP50 presiahne 0,9 už okolo 20. epochy. Najlepší výsledok je v **44. epoche**, potom early stopping ukončil tréning v **64. epoche**. Trénovacia strata ďalej plynulo klesá (box loss 0,19 na konci), ale validačná box loss sa po približne 45. epoche zastaví na hodnote okolo 0,71. Rastúci rozdiel medzi trénovacou a validačnou stratou je znak začínajúceho preučenia: sieť si zapamätáva trénovacie obrazy a validačné výsledky sa už nezlepšujú. Tréning trval 3,3 minúty.

**YOLOv8s s augmentáciou** (`runs/yolov8s_aug/results.png`)

![YOLO s augmentáciou](runs/yolov8s_aug/results.png)

Učenie je pomalšie a trénovacia strata je vyššia (box loss 1,08 na konci), pretože augmentované obrazy sú pre sieť ťažšie a v každej epoche iné. Sieť sa nepreučí: validačná strata klesá spolu s trénovacou počas celého tréningu. Early stopping sa nespustil, prešlo všetkých 100 epoch a najlepší model je z **96. epochy**. Skok vo validačných metrikách aj stratách okolo 90. epochy je spôsobený vypnutím mozaiky v posledných 10 epochách (`close_mosaic`): sieť vtedy vidí obrazy, ktoré sa podobajú na validačné. mAP50-95 ešte rastie, takže sieť pri 100 epochách nekonvergovala úplne. Tréning trval 8,3 minúty.

**Faster R-CNN** (`runs/eval/frcnn_learning_curves.png`)

![Faster R-CNN priebeh učenia](runs/eval/frcnn_learning_curves.png)

Trénovacia strata klesá rýchlo počas prvých 5 epoch a potom už len pomaly. Validačné metriky sú okolo 0,8 už po 5. epoche a najlepšie val mAP50 (**0,936**) dosiahne sieť v **20. epoche**. Potom sa metriky už nezlepšujú, iba kolíšu medzi 0,83 a 0,92, a early stopping ukončil tréning v **40. epoche**. Recall kolíše viac ako precision, pretože validačná množina má len 103 objektov a každý nenájdený defekt zníži recall približne o 1 %. Faster R-CNN konverguje v epochách najrýchlejšie zo všetkých troch modelov. Pomáha tomu predtrénovaný dvojstupňový detektor, ktorý pracuje s navrhnutými oblasťami a nepotrebuje sa učiť lokalizáciu od začiatku. Jedna epocha je však výrazne pomalšia ako pri YOLO.

**Porovnanie validačného mAP50 počas tréningu** (`runs/eval/val_mAP50_comparison.png`)

![Porovnanie val mAP50](runs/eval/val_mAP50_comparison.png)

YOLO bez augmentácie a Faster R-CNN dosiahnu val mAP50 okolo 0,9 za 10–20 epoch. YOLO s augmentáciou sa učí pomalšie a hranicu 0,9 dosiahne až okolo 65. epochy.

### 6.2 Metriky na validačných a testovacích dátach

Metriky najlepšieho modelu (`best.pt`) každého behu (`runs/eval/metrics.csv`):

| Model | Dáta | Precision | Recall | mAP50 |
|---|---|---|---|---|
| YOLOv8s bez augmentácie | val | 0,906 | 0,915 | 0,936 |
| YOLOv8s s augmentáciou | val | 0,889 | **0,948** | 0,900 |
| Faster R-CNN | val | **0,915** | 0,930 | **0,936** |
| YOLOv8s bez augmentácie | test | 0,949 | 0,945 | 0,941 |
| YOLOv8s s augmentáciou | test | 0,941 | **0,966** | 0,955 |
| Faster R-CNN | test | **0,956** | 0,930 | **0,975** |

AP50 jednotlivých tried:

| Model | Dáta | burr | circular_cavity | excess_material | scratch |
|---|---|---|---|---|---|
| YOLOv8s bez augmentácie | val | 0,920 | 0,940 | 0,908 | 0,977 |
| YOLOv8s s augmentáciou | val | 0,915 | 0,865 | 0,869 | 0,950 |
| Faster R-CNN | val | 0,978 | 0,902 | 0,889 | 0,975 |
| YOLOv8s bez augmentácie | test | 0,957 | 1,000 | 0,817 | 0,988 |
| YOLOv8s s augmentáciou | test | 0,991 | 1,000 | 0,830 | 1,000 |
| Faster R-CNN | test | 0,986 | 0,991 | 0,921 | 1,000 |

Precision a Recall sú uvedené v bode krivky s najvyšším F1 skóre (kompromis medzi P a R). Pri YOLO ich počíta ultralytics, pri Faster R-CNN sa počítajú z PR krivky z knižnice torchmetrics (101 bodov recallu). mAP50 počítajú obe knižnice rovnakým spôsobom (101-bodová interpolácia pri IoU 0,5), Precision a Recall sú preto medzi YOLO a Faster R-CNN porovnateľné len približne.

**Na veľkosť rozdielov treba dávať pozor.** Testovacia množina má len 110 objektov a trieda `excess_material` iba 16. Jeden nenájdený alebo navyše detegovaný objekt teda zmení AP tejto triedy o niekoľko percent a celkové mAP50 približne o 1 percentuálny bod. Každý model bol trénovaný iba raz (jeden seed), takže rozdiely 1–2 percentuálne body nie sú štatisticky preukazné.

### 6.3 Precision-recall krivky (testovacie dáta)

| YOLOv8s bez augmentácie | YOLOv8s s augmentáciou | Faster R-CNN |
|---|---|---|
| ![](runs/eval/yolov8s_noaug_test/BoxPR_curve.png) | ![](runs/eval/yolov8s_aug_test/BoxPR_curve.png) | ![](runs/eval/frcnn_test_PR_curve.png) |

PR krivka ukazuje presnosť (precision) pri rastúcom recalle, keď sa postupne znižuje prah istoty detekcie. Plocha pod krivkou je AP. Ideálny detektor má krivku v pravom hornom rohu (P = 1 pri R = 1).

- Všetky tri modely majú precision 1,0 až do recallu okolo 0,4–0,7: najistejšie detekcie sú vždy správne.
- Triedy `circular_cavity` a `scratch` sú takmer dokonalé (AP 0,99–1,0) pri všetkých modeloch. Jamky majú výrazný kruhový tvar a škrabance výrazný podlhovastý tvar.
- Najťažšia trieda je **`excess_material`**: jej krivka padá na nulu pri recalle okolo 0,88 pri oboch YOLO modeloch, teda 2 zo 16 objektov YOLO nenájde vôbec. Faster R-CNN dosiahne recall až 0,94 a má najvyššie AP tejto triedy (0,921 oproti 0,817 a 0,830). Ide o najmenej zastúpenú triedu v trénovacích dátach (44 objektov) a prevýšenie materiálu sa na podložke ťažšie odlišuje od odleskov.
- Pri vysokom recalle priemerná krivka všetkých modelov klesá (pri YOLO bez augmentácie až na 0,43), lebo posledné ťažké objekty sa dajú zachytiť len pri nízkom prahu istoty, kde pribúdajú falošné detekcie.

PR krivky na validačných dátach sú v `runs/eval/yolov8s_*_val/BoxPR_curve.png` a `runs/eval/frcnn_val_PR_curve.png`.

### 6.4 Vplyv augmentácie

| | YOLO bez augmentácie | YOLO s augmentáciou |
|---|---|---|
| Najlepšia epocha / koniec tréningu | 44 / 64 (early stopping) | 96 / 100 |
| Čas tréningu | 3,3 min | 8,3 min |
| val mAP50 | **0,936** | 0,900 |
| test mAP50 | 0,941 | **0,955** |
| test Recall | 0,945 | **0,966** |
| Rozdiel train/val box loss na konci | 0,19 / 0,72 (preučenie) | 1,08 / 0,94 (bez preučenia) |

Augmentácia **nepriniesla jednoznačné zlepšenie**. Na validačných dátach je lepší model bez augmentácie (o 3,6 b.), na testovacích model s augmentáciou (o 1,4 b.). Augmentácia však jasne zmenila spôsob, akým sa sieť učí:

1. **Regularizácia:** bez augmentácie sa sieť preučí. Trénovacia strata klesne až na 0,19, ale validačná sa zastaví na 0,72 a early stopping ukončí tréning v 64. epoche. S augmentáciou je trénovacia aj validačná strata podobná a obe klesajú počas celého tréningu.
2. **Lepšia generalizácia:** model s augmentáciou má na testovacích dátach vyšší recall (0,966 oproti 0,945) a vyššie AP pri `burr` a `scratch`. Testovacie dáta sú pre oba modely nové, takže tento rozdiel lepšie ukazuje schopnosť generalizovať. Validačné dáta vplývali na výber najlepšej epochy a early stopping.
3. **Pomalšia konvergencia:** s augmentáciou sieť potrebuje viac epoch. Val mAP50 rastie ešte v 96. epoche a mAP50-95 sa zvýšil najmä v posledných 10 epochách po vypnutí mozaiky. Dlhší tréning (napr. 150–200 epoch) by pravdepodobne priniesol ďalšie zlepšenie.

Dataset je homogénny: podložky sú snímané rovnakým zariadením, z rovnakého uhla a vždy v strede obrazu. Testovacie obrazy sú preto veľmi podobné trénovacím a preučený model bez augmentácie na nich stále funguje dobre. Prínos augmentácie by bol väčší pri obrazoch z iných podmienok, napríklad pri vlastných fotkách podložiek nafotených mobilom.

### 6.5 Porovnanie YOLO a Faster R-CNN

Faster R-CNN bol trénovaný s rovnakými spoločnými hyperparametrami ako YOLO (SGD, lr0 = 0,01, lineárny pokles, warmup 3 epochy, batch 8, obraz 512, max. 100 epoch, early stopping 20) a s augmentáciou. Priamo porovnateľný je preto najmä s YOLO s augmentáciou.

| | YOLOv8s s augmentáciou | Faster R-CNN |
|---|---|---|
| Typ detektora | jednostupňový | dvojstupňový (RPN + ROI hlava) |
| Parametre | 11,1 M | 43,3 M |
| Najlepšia epocha | 96 | 20 |
| val mAP50 | 0,900 | **0,936** |
| test mAP50 | 0,955 | **0,975** |
| test Precision / Recall | 0,941 / **0,966** | **0,956** / 0,930 |
| test AP50 `excess_material` | 0,830 | **0,921** |

- **Presnosť:** Faster R-CNN má najvyššie mAP50 na validačných aj testovacích dátach. Najväčší rozdiel je pri najťažšej triede `excess_material`, ktorú dvojstupňový detektor zachytí lepšie vďaka spresneniu navrhnutých oblastí v druhom stupni. Pri ostatných triedach sú modely takmer rovnaké.
- **Precision vs. recall:** Faster R-CNN má vyššiu precision (menej falošných detekcií), YOLO s augmentáciou vyšší recall (menej prehliadnutých defektov). Pri kontrole kvality, kde je horšie prehliadnuť chybnú podložku ako vyradiť dobrú, je vyšší recall výhodou.
- **Rýchlosť učenia:** Faster R-CNN dosiahol najlepší výsledok už v 20. epoche, YOLO s augmentáciou až v 96. Jedna epocha Faster R-CNN je však výrazne pomalšia (približne 4× viac parametrov).
- **Rýchlosť inferencie:** YOLOv8s spracuje obraz za ~4,5 ms (RTX 3060 Laptop, pri vyhodnotení), čo je vhodné aj na detekciu v reálnom čase na výrobnej linke. Faster R-CNN je výrazne pomalší.

Rozdiely v mAP50 medzi modelmi sú 2–4 percentuálne body, pri testovacej množine so 110 objektmi teda zodpovedajú niekoľkým objektom (pozri poznámku v kap. 6.2).

## 7. Záver

- Všetky tri detektory zvládajú úlohu veľmi dobre: na testovacích dátach dosahujú **mAP50 0,94–0,98** a precision aj recall nad 0,93.
- Najlepšie mAP50 má **Faster R-CNN** (val 0,936, test 0,975), najmä vďaka lepšej detekcii triedy `excess_material`.
- **Augmentácia** pri YOLO zabránila preučeniu a zlepšila výsledky na testovacích dátach (mAP50 0,941 → 0,955, recall 0,945 → 0,966). Na validačných dátach však bol lepší model bez augmentácie a sieť s augmentáciou potrebovala na tréning 2,5× viac času. Pri takomto malom a homogénnom datasete nie je prínos augmentácie jednoznačný.
- Najťažšou triedou pre všetky modely je `excess_material`. Ide o najmenej zastúpenú triedu, ktorej by najviac pomohli ďalšie anotované obrazy.
- Pre nasadenie na linke by bol vhodnejší YOLOv8s s augmentáciou: je o niečo menej presný, ale výrazne rýchlejší a má najvyšší recall. Ak rýchlosť nie je dôležitá, najpresnejší je Faster R-CNN.

## 8. Samostatný test na vlastných fotografiách podložiek

### 8.1 Dáta a postup

Z 10 vlastných fotografií skupín podložiek vzniklo 232 výrezov s rozmerom 512 × 512 px. Osem fotografií obsahovalo po 25 označených pozícií, dve po 16. Defekty boli ručne označené ohraničujúcimi rámčekmi vo formáte YOLO. Množina obsahuje 48 výrezov bez anotovaného defektu a 303 anotácií. Z toho je 74 zárezov, 101 jamiek, 42 prevýšení materiálu a 86 škrabancov. Dva pohľady môžu zachytávať tú istú podložku, preto počet výrezov nevyjadruje počet nezávislých kusov.

Príkaz `uv run zadanie2 eval-custom` vyhodnotil uložené modely na výrezoch z `dataset/custom/` bez ďalšieho trénovania. Výsledky sú v `runs/eval_custom/metrics.csv`. Na priame porovnanie používame aj výsledky z dodanej testovacej množiny z aktuálneho vyhodnotenia v `runs/eval/metrics.csv`. Kapitola 6 zachytáva pôvodný experiment.

### 8.2 Výsledky a porovnanie

| Model | Precision (vlastné) | Recall (vlastné) | mAP50 (vlastné) | mAP50 (dodané) |
|---|---:|---:|---:|---:|
| YOLOv8s bez augmentácie | 0,337 | 0,260 | 0,172 | 0,936 |
| YOLOv8s s augmentáciou | 0,518 | 0,406 | 0,374 | 0,944 |
| Faster R-CNN | **0,583** | **0,540** | **0,512** | **0,969** |

Na vlastných fotografiách mal najvyššie hodnoty všetkých troch metrík **Faster R-CNN**. Jeho recall 0,540 však ukazuje, že pri vyhodnotenom nastavení zostala podstatná časť defektov nezachytená. Augmentácia zvýšila mAP50 modelu YOLOv8s na vlastných fotografiách o **20,2 percentuálneho bodu**, z 0,172 na 0,374. Na dodanej testovacej množine bol rozdiel 0,8 percentuálneho bodu.

### 8.3 Analýza chýb

Pri YOLOv8s s augmentáciou bolo AP50 najnižšie pre jamky (0,204) a prevýšenia materiálu (0,260). Vyššie AP50 dosiahli zárezy (0,506) a škrabance (0,526). Pri malých jamkách môže aj mierny posun rámčeka znížiť prekryv s anotáciou pod hranicu 0,50 IoU.

Vlastné fotografie sa od dodanej množiny líšia osvetlením, pozadím a kompozíciou. Pri kontrole predikcií sa objavili aj prípady, keď detektor vyhodnotil ručne písané označenia pri podložkách ako prevýšenie materiálu. Po spresnení výrezov a anotácií stúplo mAP50 oproti prvému vyhodnoteniu vlastných fotografií z 0,154 na 0,172, z 0,334 na 0,374 a z 0,452 na 0,512 pri jednotlivých modeloch v poradí tabuľky. Ide o zmenu vyhodnocovacích dát. Váhy modelov ostali rovnaké.

Výsledky z dodanej testovacej množiny teda dávajú výrazne priaznivejší obraz než výsledky na vlastných fotografiách. Na týchto snímkach pomohla augmentácia modelu YOLOv8s a najlepšie výsledky dosiahol Faster R-CNN. Súhrnné metriky neposkytujú údaje o spoľahlivosti pri nasadení v iných snímacích podmienkach.
