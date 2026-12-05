# Detekcia defektov podložiek

`uv run zadanie2` natrénuje oba varianty YOLOv8s aj Faster R-CNN a vyhodnotí ich na dodanej validačnej a testovacej množine. Podrobnosti o experimente a výsledky sú v [dokumentácii](DOKUMENTACIA.pdf).

Oba detektory automaticky použijú CUDA, prípadne MPS (Metal) na podporovanom Macu. Ak PyTorch nesprístupní GPU, príkazy použijú CPU.

## Samostatný test na vlastných fotografiách

Pripravte päť vlastných fotografií pre každý zo štyroch typov defektov. Podložku vyrežte, upravte snímku na 512 × 512 px a označte defekty. Snímky JPG alebo PNG uložte do `dataset/custom/images/` a anotácie do `dataset/custom/labels/`. Každá snímka potrebuje súbor `.txt` s rovnakým základným názvom. Riadok anotácie má formát YOLO `class x_center y_center width height` s normalizovanými súradnicami. Identifikátory tried sú `0 burr`, `1 circular_cavity`, `2 excess_material` a `3 scratch`.

Po natrénovaní modelov spustite:

```bash
uv run zadanie2 eval-custom
```

Príkaz použije `runs/yolov8s_noaug/weights/best.pt`, `runs/yolov8s_aug/weights/best.pt` a `runs/frcnn/best.pt`. Výsledky všetkých troch modelov zapíše do `runs/eval_custom/metrics.csv` a do rovnakého adresára uloží aj grafy precision–recall. Tieto výsledky použite na porovnanie detektorov na vlastných fotografiách. Označené snímky a anotácie patria na Google Disk k dodanému datasetu do adresára `Testovacie_obrazy_podloziek`.
