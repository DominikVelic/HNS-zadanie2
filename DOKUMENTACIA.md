---
geometry: "a4paper, left=1.5cm, right=1.5cm, top=2cm, bottom=2cm"
---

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

Podľa zadania sa YOLO trénuje **bez augmentácie a s augmentáciou**, aby bol vidieť vplyv augmentácie. Na porovnanie sa s rovnakými spoločnými hyperparametrami trénuje **Faster R-CNN**. Pre obe siete sa vyhodnocujú Precision, Recall a mAP50 na validačných a testovacích dátach, priebehy učenia a precision-recall krivky. Modely sa nakoniec samostatne otestujú na vlastných fotografiách podložiek.

## 2. Dataset

Dataset `tp26_detection` (Roboflow, export vo formáte YOLO) je už rozdelený na trénovaciu, validačnú a testovaciu časť. Všetky obrazy majú rozmer **512 × 512**.

| Časť | Obrazy | z toho bez defektu (`good`) | burr | circular_cavity | excess_material | scratch |
|---|---|---|---|---|---|---|
| train | 315 | 135 | 113 | 87 | 44 | 73 |
| valid | 104 | 46 | 36 | 24 | 15 | 28 |
| test | 111 | 46 | 34 | 30 | 16 | 30 |

Čísla pri triedach sú počty označených objektov (bounding boxov). Približne 43 % obrazov tvoria podložky bez defektu, ktoré majú prázdny súbor s anotáciami. Detektor sa na nich učí, že pri bežnom povrchu podložky nemá hlásiť nič. Najmenej zastúpená trieda je `excess_material` (44 objektov v trénovacej množine), čo sa prejavuje aj na výsledkoch (pozri kap. 6.3).

## 3. Implementácia

Kód je v balíku `src/zadanie2/`:

| Súbor | Obsah |
|---|---|
| `config.py` | cesty, názvy tried a spoločné hyperparametre |
| `yolo.py` | trénovanie YOLOv8s bez a s augmentáciou (knižnica ultralytics) |
| `frcnn.py` | dataset, model Faster R-CNN, trénovacia slučka a vyhodnotenie (torchvision, torchmetrics) |
| `evaluate.py` | vyhodnotenie všetkých modelov na val, test a vlastných fotografiách, PR krivky, priebehy učenia, tabuľka metrík |

Spustenie:

```bash
uv run zadanie2            # všetko: yolo + frcnn + eval + eval-custom
uv run zadanie2 yolo       # len YOLO (bez aj s augmentáciou)
uv run zadanie2 frcnn      # len Faster R-CNN
uv run zadanie2 eval       # len vyhodnotenie na val a test
uv run zadanie2 eval-custom  # len vyhodnotenie na vlastných fotografiách
```

Výsledky sa ukladajú do `runs/`: `runs/yolov8s_noaug/`, `runs/yolov8s_aug/`, `runs/frcnn/`, `runs/eval/` a `runs/eval_custom/`.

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
| Max. počet epoch | 120 | sieť s augmentáciou konverguje pomaly a potrebuje viac epoch |
| Early stopping | 40 epoch bez zlepšenia | pri kratšom čakaní (10 epoch) sa tréning s augmentáciou zastavil predčasne, už v 25. epoche; zastaví tréning, keď sa validačná metrika prestane zlepšovať; ukladá sa najlepší model (`best.pt`) |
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
| Rozmazanie (Albumentations `Blur`, max. jadro 7) | 0 | pravdepodobnosť 0,5 |

Podložky sú okrúhle, takže prevrátenie a rotácia nemenia význam anotácie. Augmentácia farby (HSV) pokrýva rozdielne osvetlenie a farbu podložiek v datasete (strieborné, žlté, tmavé). Rozmazanie napodobňuje menej ostré fotografie z mobilu. Pri behu bez augmentácie sú vypnuté aj predvolené transformácie Albumentations (`augmentations=[]`).

Faster R-CNN sa trénuje s augmentáciou (`torchvision.transforms.v2`), ktorá zodpovedá YOLO behu s augmentáciou, okrem mozaiky, MixUp a rozmazania, ktoré sa tu nepoužívajú: horizontálne a vertikálne prevrátenie, `RandomAffine` (±15°, posun 10 %, mierka 0,5–1,5) a `ColorJitter`. Transformácie v2 posúvajú bounding boxy spolu s obrazom a boxy, ktoré vypadnú z obrazu, sa odstránia (`SanitizeBoundingBoxes`).

## 6. Výsledky na dodanom datasete

### 6.1 Priebehy učenia

**YOLOv8s bez augmentácie** (`runs/yolov8s_noaug/results.png`)

![YOLO bez augmentácie](runs/yolov8s_noaug/results.png)

Sieť sa učí veľmi rýchlo, val mAP50 prvýkrát prekročí 0,9 už v 13. epoche. Najlepší model je zo **71. epochy** a early stopping ukončil tréning v **111. epoche**. Trénovacia box loss klesá až na 0,10, ale validačná sa zhruba od 50. epochy drží okolo 0,75. Tento rozdiel je znakom preučenia: sieť sa ďalej prispôsobuje trénovacím obrazom, no validačné výsledky sa už nezlepšujú.

**YOLOv8s s augmentáciou** (`runs/yolov8s_aug/results.png`)

![YOLO s augmentáciou](runs/yolov8s_aug/results.png)

Učenie je pomalšie a metriky viac kolíšu, pretože sieť vidí v každej epoche inak upravené obrazy. Val mAP50 prekročí 0,9 až v 52. epoche. Trénovacia box loss je na konci 1,13 a validačná 0,85, takže preučenie nevidno. Trénovacia strata je vyššia preto, že sa počíta na ťažších, augmentovaných obrazoch. Najlepší model je zo **115. epochy** zo 120 a early stopping sa nespustil. V posledných 10 epochách, keď je mozaika vypnutá, trénovacia strata ešte viditeľne klesla. mAP50-95 rástlo až do konca, dlhší tréning by teda mohol ešte pomôcť.

**Faster R-CNN** (`runs/eval/frcnn_learning_curves.png`)

![Faster R-CNN priebeh učenia](runs/eval/frcnn_learning_curves.png)

Trénovacia strata prudko klesá počas prvých 7 epoch, potom už len pomaly. Najlepšie val mAP50 (**0,923**) dosiahla sieť v **11. epoche**. Ďalej mAP50 iba kolísalo medzi 0,80 a 0,92 a early stopping ukončil tréning v **51. epoche**.

**Porovnanie validačného mAP50 počas tréningu** (`runs/eval/val_mAP50_comparison.png`)

![Porovnanie val mAP50](runs/eval/val_mAP50_comparison.png)

YOLO bez augmentácie a Faster R-CNN sa k hodnote 0,9 dostanú za 10 až 15 epoch, YOLO s augmentáciou ich dobehne až v druhej polovici tréningu.

### 6.2 Metriky na validačných a testovacích dátach

Metriky najlepšieho modelu (`best.pt`) z každého behu (`runs/eval/metrics.csv`):

| Model | Dáta | Precision | Recall | mAP50 |
|---|---|---:|---:|---:|
| YOLOv8s bez augmentácie | val | 0,889 | 0,922 | **0,934** |
| YOLOv8s s augmentáciou | val | 0,862 | 0,907 | 0,886 |
| Faster R-CNN | val | **0,894** | **0,930** | 0,923 |
| YOLOv8s bez augmentácie | test | 0,920 | 0,918 | 0,937 |
| YOLOv8s s augmentáciou | test | **0,972** | **0,966** | **0,969** |
| Faster R-CNN | test | 0,955 | 0,930 | 0,957 |

AP50 jednotlivých tried pre YOLO:

| Model | Dáta | burr | circular_cavity | excess_material | scratch |
|---|---|---:|---:|---:|---:|
| YOLOv8s bez augmentácie | val | 0,948 | 0,955 | 0,897 | 0,937 |
| YOLOv8s s augmentáciou | val | 0,757 | 0,955 | 0,885 | 0,946 |
| YOLOv8s bez augmentácie | test | 0,974 | 0,988 | 0,791 | 0,996 |
| YOLOv8s s augmentáciou | test | 0,950 | 1,000 | 0,927 | 1,000 |

Poznámky k meraniu:

- **Precision a Recall** sú uvedené v bode s najvyšším F1 skóre. Pri YOLO ich počíta ultralytics, pri Faster R-CNN sa odčítavajú zo 101-bodovej PR krivky z torchmetrics, preto sú medzi sieťami porovnateľné len približne.
- **`rect=False`:** ultralytics pri samostatnej validácii štandardne pridáva okolo obrazov 512 × 512 sivý okraj. Faster R-CNN ho nedostáva, preto je vo všetkých záverečných vyhodnoteniach vypnutý. Validácia počas tréningu okraj používala, a tak sa hodnoty v grafoch učenia mierne líšia od tabuľky. Najviac sa to prejavilo pri YOLO s augmentáciou na validačných dátach (0,936 s okrajom, 0,886 bez neho).
- **Veľkosť rozdielov:** testovacia množina má 110 objektov a trieda `excess_material` iba 16. Jeden objekt tak posunie recall tejto triedy o približne 6 percentuálnych bodov (p. b.). Každý model bol navyše trénovaný len raz, preto rozdiely niekoľkých p. b. nemožno považovať za preukázané.

### 6.3 Precision-recall krivky (testovacie dáta)

| YOLOv8s bez augmentácie | YOLOv8s s augmentáciou | Faster R-CNN |
|---|---|---|
| ![](runs/eval/yolov8s_noaug_test/BoxPR_curve.png) | ![](runs/eval/yolov8s_aug_test/BoxPR_curve.png) | ![](runs/eval/frcnn_test_PR_curve.png) |

PR krivka ukazuje, ako sa mení precision pri rastúcom recalle, keď sa postupne znižuje prah istoty. Plocha pod krivkou je AP, ideálna krivka prechádza pravým horným rohom.

- `circular_cavity` a `scratch` zvládajú všetky tri modely takmer bezchybne.
- Najťažšia je trieda **`excess_material`**, ktorá je v trénovacích dátach zastúpená najmenej (44 objektov). YOLO bez augmentácie nájde najviac 14 zo 16 objektov, s augmentáciou 15 zo 16. Faster R-CNN nájde posledný objekt až pri veľmi nízkej precision (okolo 0,04).
- YOLO s augmentáciou si drží precision blízko 1 až po recall okolo 0,94, čomu zodpovedá najvyššie mAP50.

PR krivky na validačných dátach sú v `runs/eval/yolov8s_*_val/BoxPR_curve.png` a `runs/eval/frcnn_val_PR_curve.png`.

## 7. Samostatný test na vlastných fotografiách

### 7.1 Dáta a postup

Z 10 vlastných fotografií skupín podložiek (osem po 25 kusov, dve po 16) vzniklo **232 výrezov** s rozmerom 512 × 512 px. Defekty boli ručne označené v nástroji Roboflow. Rámčeky defekt tesne obopínajú, aby spôsob označenia zodpovedal trénovacím, validačným a testovacím dátam. Žiadny z výrezov sa nepoužil na trénovanie.

| Výrezy | z toho bez defektu | burr | circular_cavity | excess_material | scratch | Spolu objektov |
|---:|---:|---:|---:|---:|---:|---:|
| 232 | 48 | 76 | 113 | 42 | 89 | 320 |

Tá istá podložka môže byť na viacerých fotografiách, počet výrezov preto nezodpovedá počtu rôznych kusov. Vyhodnotenie sa spúšťa príkazom `uv run zadanie2 eval-custom` a výsledky sú v `runs/eval_custom/`.

### 7.2 Výsledky

| Model | Precision | Recall | mAP50 (vlastné) | mAP50 (test) | Pokles |
|---|---:|---:|---:|---:|---:|
| YOLOv8s bez augmentácie | 0,589 | 0,427 | 0,428 | 0,937 | −50,9 p. b. |
| YOLOv8s s augmentáciou | 0,609 | 0,662 | 0,628 | **0,969** | −34,1 p. b. |
| Faster R-CNN | **0,611** | **0,730** | **0,669** | 0,957 | **−28,8 p. b.** |

| AP50 tried (vlastné) | burr | circular_cavity | excess_material | scratch |
|---|---:|---:|---:|---:|
| YOLOv8s bez augmentácie | 0,257 | 0,634 | 0,251 | 0,572 |
| YOLOv8s s augmentáciou | 0,489 | 0,701 | 0,592 | 0,729 |

| YOLOv8s bez augmentácie | YOLOv8s s augmentáciou | Faster R-CNN |
|---|---|---|
| ![](runs/eval_custom/yolov8s_noaug_custom/BoxPR_curve.png) | ![](runs/eval_custom/yolov8s_aug_custom/BoxPR_curve.png) | ![](runs/eval_custom/frcnn_custom_PR_curve.png) |

Ukážka pre YOLOv8s s augmentáciou, vľavo anotácie, vpravo predikcie:

| Anotácie | Predikcie |
|---|---|
| ![](runs/eval_custom/yolov8s_aug_custom/val_batch1_labels.jpg) | ![](runs/eval_custom/yolov8s_aug_custom/val_batch1_pred.jpg) |

### 7.3 Analýza chýb

- **Iné podmienky snímania.** Vlastné fotografie majú iné osvetlenie, pozadie aj uhol pohľadu a výrezy z fotografie celej skupiny sú menej ostré. Všetky modely preto oproti testovacím dátam výrazne klesli.
- **Najťažšia trieda je `burr`.** Pri YOLO s augmentáciou aj pri Faster R-CNN má najhoršiu PR krivku. Pri YOLO bez augmentácie je na tom podobne zle aj `excess_material`.
- **Ručne písané čísla.** Pri niektorých podložkách je na papieri číslo napísané fixkou. YOLO s augmentáciou ho na kontrolovaných ukážkach viackrát označilo za `burr` alebo `excess_material`.
- **Falošné poplachy na dobrých podložkách.** Aspoň jednu detekciu s istotou nad 0,25 malo zo 48 výrezov bez defektu 13 pri YOLO bez augmentácie, 18 pri YOLO s augmentáciou a 27 pri Faster R-CNN. Na 46 dobrých podložkách z testovacích dát to bolo 0, 0 a 1.

## 8. Vplyv augmentácie

| | YOLO bez augmentácie | YOLO s augmentáciou |
|---|---:|---:|
| Najlepšia epocha / koniec tréningu | 71 / 111 | 115 / 120 |
| Box loss na konci (train / val) | 0,10 / 0,76 | 1,13 / 0,85 |
| val mAP50 | **0,934** | 0,886 |
| test mAP50 | 0,937 | **0,969** |
| vlastné fotografie mAP50 | 0,428 | **0,628** |

1. **Na dodanom datasete nie je prínos jednoznačný.** Na testovacích dátach je lepší model s augmentáciou (o 3,2 p. b.), na validačných model bez nej (o 4,9 p. b.). Rozdiel na validačných dátach spôsobuje najmä trieda `burr` (0,757 oproti 0,948). Dodané obrazy sú si navzájom podobné, takže aj preučený model na nich funguje dobre.
2. **Na vlastných fotografiách augmentácia výrazne pomohla.** mAP50 stúplo o **20,0 p. b.** a recall z 0,427 na 0,662. Zlepšili sa všetky štyri triedy, najviac `excess_material` a `burr`.
3. **Augmentácia obmedzila preučenie.** Sieť videla rôzne farby, mierky, natočenia a rozmazanie, preto je menej viazaná na vzhľad trénovacích fotografií. Cenou je pomalšia konvergencia.

Podiel jednotlivých augmentácií sa samostatne neskúmal.

## 9. Porovnanie YOLO a Faster R-CNN

Faster R-CNN používa rovnaké spoločné hyperparametre a podobnú augmentáciu, priamo porovnateľný je preto s YOLO s augmentáciou.

| | YOLOv8s s augmentáciou | Faster R-CNN |
|---|---:|---:|
| Typ detektora | jednostupňový | dvojstupňový |
| Parametre | 11,1 M | 43,3 M |
| Najlepšia epocha / koniec tréningu | 115 / 120 | 11 / 51 |
| val mAP50 | 0,886 | **0,923** |
| test mAP50 | **0,969** | 0,957 |
| vlastné fotografie mAP50 | 0,628 | **0,669** |
| vlastné fotografie Recall | 0,662 | **0,730** |
| dobré vlastné podložky s falošným poplachom | **18 / 48** | 27 / 48 |

### Prečo je Faster R-CNN na vlastných fotografiách lepší

Faster R-CNN **nie je lepší všade**: na testovacích dátach vedie YOLO s augmentáciou o 1,2 p. b. Na vlastných fotografiách má Faster R-CNN mAP50 vyššie o 4,1 p. b. Precision majú oba modely prakticky rovnakú (0,611 a 0,609), rozdiel je v **recalle**: Faster R-CNN nájde viac defektov. Pravdepodobné dôvody:

1. **Dva stupne detekcie.** Region Proposal Network najprv navrhne oblasti, kde by mohol byť objekt. Druhý stupeň z každej oblasti vyreže príznaky, určí triedu a ešte raz spresní rámček. YOLO predikuje triedu aj rámček v jednom prechode. Druhé spresnenie môže pomôcť pri malých defektoch, kde o uznaní detekcie (IoU ≥ 0,5) rozhoduje niekoľko pixelov.
2. **Väčšia predtrénovaná sieť.** Má približne 4× viac parametrov a chrbticu ResNet-50 s FPN. Bohatšie príznaky z COCO sa môžu lepšie preniesť na fotografie s iným vzhľadom.
3. **Skorý najlepší model.** Najlepšie váhy sú už z 11. epochy, sieť sa teda menej prispôsobila trénovacím obrazom.

Ide o vysvetlenie na základe architektúry a priebehu učenia. Vplyv jednotlivých faktorov sme samostatnými pokusmi neoverovali a výsledok vychádza z jedného tréningu každého modelu.

Vyšší recall má aj nevýhodu: Faster R-CNN častejšie hlási defekt na dobrej podložke.

## 10. Záver

- Na dodaných testovacích dátach fungujú všetky tri detektory veľmi dobre (**mAP50 0,94 až 0,97**). Najlepší je **YOLOv8s s augmentáciou** (0,969).
- Na vlastných fotografiách výsledky klesli na **0,43 až 0,67**. Najlepší je **Faster R-CNN** (0,669), tesne za ním YOLOv8s s augmentáciou (0,628).
- **Augmentácia** mala na dodanom datasete nejednoznačný vplyv, na vlastných fotografiách však zvýšila mAP50 modelu YOLO o 20 p. b. Jej hlavným prínosom je lepšia generalizácia na iné podmienky snímania.
- Vysoké skóre na testovacích dátach nezaručuje rovnakú úspešnosť na iných fotografiách.
- Celkovo je najlepším kompromisom **YOLOv8s s augmentáciou**: je menší a na vlastných fotografiách má menej falošných poplachov na dobrých podložkách. Ak je najdôležitejšie neprehliadnuť defekt, vhodnejší je Faster R-CNN.
- Ďalšie zlepšenie by mohli priniesť fotografie z rôznych podmienok v trénovacích dátach, viac príkladov `excess_material` a fotenie na čistom papieri bez popisov.
