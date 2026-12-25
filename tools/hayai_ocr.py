#!/usr/bin/env python3
# Standalone Hayai OCR command-line runner for one image.
import argparse, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from hayai_onnx_infer import HayaiONNXPipeline
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('image')
    ap.add_argument('--model-dir', default=os.path.join(ROOT, 'models', 'hayai-ocr'))
    ap.add_argument('--precision', default='fp32')
    args = ap.parse_args()

    pipe = HayaiONNXPipeline(args.model_dir, precision=args.precision, providers=['CPUExecutionProvider'])
    img = Image.open(args.image)
    text = pipe.ocr(img, max_patches='auto')
    print(text)

if __name__ == '__main__':
    main()
