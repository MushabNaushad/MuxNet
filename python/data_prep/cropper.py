import cv2
import xml.etree.ElementTree as ET
from pathlib import Path

def parse_xml(path):
    tree = ET.parse(path)
    root = tree.getroot()

    results = []

    for obj in root.findall("object"):
        letter = obj.find("name").text.strip()

        bndbox = obj.find("bndbox")
        xmin = int(float(bndbox.find("xmin").text))
        xmax = int(float(bndbox.find("xmax").text))
        ymin = int(float(bndbox.find("ymin").text))
        ymax = int(float(bndbox.find("ymax").text))

        results.append((letter, (xmin, ymin, xmax, ymax)))

    return results

xml_dir = Path("annotations")
img_dir = Path("images")
output_dir = Path("Cropped")
output_dir.mkdir(parents=True, exist_ok=True)
count = {}

for xml_path in xml_dir.glob("*.xml"):
    candidate = img_dir / f"{xml_path.stem}.png"

    if not candidate.exists():
        print(f"Missing image for {xml_path.name}")
        continue

    xlm_info = parse_xml(xml_path)
    img = cv2.imread(str(candidate))
    if img is not None:
        img_h, img_w = img.shape[:2]
        for i,data in enumerate(xlm_info):
            letter = data[0]
            xmin, ymin, xmax, ymax = data[1]
            xmin, ymin = max(0, xmin), max(0, ymin)
            xmax, ymax = min(img_w, xmax), min(img_h, ymax)
            if xmax <= xmin or ymax <= ymin:
                continue

            count[letter] = count.get(letter, 0) + 1

            cropped = img[ymin:ymax, xmin:xmax]
            dest_path = output_dir / f"{letter}" / f"{xml_path.stem}_{i}.png"
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(dest_path), cropped)

            


    