"""
demo.py  –  VQA Vietnamese Food  |  Gradio Interface
=======================================================
Chạy:
    python demo.py \
        --img_base  Dataset/ \
        --model_A1  checkpoints/A1_lstm/best.pt \
        --model_A2  checkpoints/A2_transformer/best.pt \
        --model_B2  checkpoints/B2_blip_finetune/best \
        --share

Nếu chưa có checkpoint:
    python demo.py --img_base Dataset/   (chạy ở placeholder mode)
"""

import os, sys, argparse, textwrap
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from data.dataset import Vocabulary, tokenize_vi, get_transforms
from models.model_A import VQAModel, build_model_A1, build_model_A2
from models.model_B import BLIPFineTuned, BLIPZeroShot

# ─────────────────────────────────────────────────────────────────────────────
# Loaders
# ─────────────────────────────────────────────────────────────────────────────

def _ckpt_dir() -> str:
    return config.CHECKPOINT_DIR


def load_model_A(ckpt_path: str, decoder_type: str):
    q_vocab_path = os.path.join(_ckpt_dir(), "q_vocab.json")
    a_vocab_path = os.path.join(_ckpt_dir(), "a_vocab.json")

    if not os.path.isfile(q_vocab_path):
        raise FileNotFoundError(
            f"Không tìm thấy vocab tại {q_vocab_path}.\n"
            "Hãy train trước: python train_A.py --decoder lstm"
        )

    q_vocab = Vocabulary.load(q_vocab_path)
    a_vocab = Vocabulary.load(a_vocab_path)
    build   = build_model_A1 if decoder_type == "lstm" else build_model_A2
    model   = build(len(q_vocab), len(a_vocab)).to(config.DEVICE)

    ckpt = torch.load(ckpt_path, map_location=config.DEVICE)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, q_vocab, a_vocab


def load_model_B(ckpt_path: str) -> BLIPFineTuned:
    model = BLIPFineTuned.load_pretrained(ckpt_path)
    model.eval().to(config.DEVICE)
    return model


def load_model_B1() -> BLIPZeroShot:
    return BLIPZeroShot(translate=True)


# ─────────────────────────────────────────────────────────────────────────────
# Inference helpers
# ─────────────────────────────────────────────────────────────────────────────

_val_transform = get_transforms("val")


@torch.no_grad()
def predict_A(model: VQAModel, q_vocab: Vocabulary, a_vocab: Vocabulary,
              pil_img: Image.Image, question: str, beam: int = 1) -> str:
    img_t = _val_transform(pil_img.convert("RGB")).unsqueeze(0).to(config.DEVICE)
    q_tok = tokenize_vi(question)
    q_ids = torch.LongTensor(
        q_vocab.encode(q_tok, config.MAX_Q_LEN)
    ).unsqueeze(0).to(config.DEVICE)
    q_len = torch.LongTensor([[min(len(q_tok), config.MAX_Q_LEN)]]).to(config.DEVICE)

    bos = a_vocab.word2idx[a_vocab.BOS]
    eos = a_vocab.word2idx[a_vocab.EOS]
    gen = model.generate(img_t, q_ids, q_len, bos, eos, beam_size=beam)
    return a_vocab.decode(gen[0].tolist())


@torch.no_grad()
def predict_B(model, pil_img: Image.Image, question: str) -> str:
    if isinstance(model, BLIPZeroShot):
        answers = model.answer([pil_img], [question])
    else:
        answers = model.generate([pil_img], [question])
    return answers[0]


# ─────────────────────────────────────────────────────────────────────────────
# Gradio UI
# ─────────────────────────────────────────────────────────────────────────────

THEME_CSS = """
.gradio-container { font-family: 'Segoe UI', sans-serif !important; }
.model-badge { display:inline-block; padding:4px 10px; border-radius:12px;
               font-size:0.85em; font-weight:600; }
footer { display:none !important; }
"""

MODEL_INFO = {
    "A1 — LSTM Decoder":        "🧠 EfficientNet-B4 + BiLSTM + Co-Attention + **LSTM Decoder**",
    "A2 — Transformer Decoder": "⚡ EfficientNet-B4 + BiLSTM + Co-Attention + **Transformer Decoder**",
    "B1 — BLIP Zero-shot":      "🔭 BLIP-VQA-base · zero-shot · dịch vi→en tự động",
    "B2 — BLIP Fine-tuned":     "🎯 BLIP-VQA-base · fine-tuned + LoRA · dịch vi→en tự động",
}

# Câu hỏi mẫu theo loại
SAMPLE_QA = [
    ("Đây là món gì?",                   "recognition"),
    ("Món này có màu gì?",               "attribute"),
    ("Đây có phải phở không?",           "yes_no"),
    ("Có bao nhiêu nguyên liệu chính?",  "counting"),
    ("Topping nằm ở đâu trong tô?",      "spatial"),
    ("Món này thường ăn nóng hay nguội?","other"),
]


def build_gradio_app(models_dict: dict):
    """
    models_dict keys: "A1 — LSTM Decoder", "A2 — Transformer Decoder",
                      "B1 — BLIP Zero-shot", "B2 — BLIP Fine-tuned"
    values: (model, q_vocab, a_vocab)  hoặc  model_b  hoặc  None
    """
    import gradio as gr

    available = [k for k, v in models_dict.items() if v is not None]
    if not available:
        available = list(MODEL_INFO.keys())   # placeholder

    def answer(image, question, model_choice, beam_size):
        if image is None:
            return "⚠️ Vui lòng tải ảnh lên.", "", ""
        if not question or not question.strip():
            return "⚠️ Vui lòng nhập câu hỏi.", "", ""

        pil_img = image if isinstance(image, Image.Image) else Image.fromarray(image)

        payload = models_dict.get(model_choice)
        if payload is None:
            return "⚠️ Mô hình chưa được nạp. Hãy train trước.", "", ""

        try:
            if model_choice.startswith("A"):
                model, qv, av = payload
                ans = predict_A(model, qv, av, pil_img, question, beam=int(beam_size))
            else:
                ans = predict_B(payload, pil_img, question)
        except Exception as e:
            ans = f"❌ Lỗi: {e}"

        info = MODEL_INFO.get(model_choice, "")
        return ans, info, f"**Câu hỏi:** {question}"

    # ── Layout ──────────────────────────────────────────────────────────────
    with gr.Blocks(title="🍜 VQA Món Ăn Việt Nam", css=THEME_CSS,
                   theme=gr.themes.Soft(primary_hue="orange")) as demo:

        gr.Markdown(
            """
            # 🍜 Hỏi Đáp Hình Ảnh · Món Ăn Việt Nam
            Upload ảnh món ăn, chọn mô hình và đặt câu hỏi bằng **tiếng Việt**.
            """
        )

        with gr.Row(equal_height=True):
            # ── Cột trái: input ───────────────────────────────────────────
            with gr.Column(scale=5):
                inp_image = gr.Image(
                    label="📷 Ảnh món ăn",
                    type="pil",
                    height=320,
                    sources=["upload", "clipboard"],
                )

                inp_question = gr.Textbox(
                    label="❓ Câu hỏi tiếng Việt",
                    placeholder="Ví dụ: Đây là món gì? / Món này có màu gì? / Đây có phải phở không?",
                    lines=2,
                )

                with gr.Row():
                    inp_model = gr.Dropdown(
                        choices=available,
                        value=available[0],
                        label="🤖 Chọn mô hình",
                        scale=3,
                    )
                    inp_beam = gr.Slider(
                        minimum=1, maximum=5, step=1, value=1,
                        label="Beam size",
                        scale=1,
                        info="(chỉ áp dụng cho A2)",
                    )

                btn_ask = gr.Button("🔍 Trả lời", variant="primary", size="lg")

            # ── Cột phải: output ──────────────────────────────────────────
            with gr.Column(scale=5):
                out_answer = gr.Textbox(
                    label="💬 Câu trả lời",
                    lines=3,
                    interactive=False,
                    elem_id="answer_box",
                )
                out_echo = gr.Markdown("", label="")
                out_model_info = gr.Markdown(
                    "",
                    label="ℹ️ Thông tin mô hình",
                )

        # ── Câu hỏi nhanh ──────────────────────────────────────────────
        gr.Markdown("### 💡 Câu hỏi mẫu theo loại")
        with gr.Row():
            for q_text, q_type in SAMPLE_QA:
                gr.Button(f"{q_text}", size="sm").click(
                    fn=lambda t=q_text: t,
                    outputs=inp_question,
                )

        # ── Examples ────────────────────────────────────────────────────
        example_imgs = _find_example_images()
        if example_imgs:
            gr.Markdown("### 🖼️ Ảnh mẫu")
            gr.Examples(
                examples=[[img, "Đây là món gì?", available[0], 1] for img in example_imgs[:4]],
                inputs=[inp_image, inp_question, inp_model, inp_beam],
                outputs=[out_answer, out_model_info, out_echo],
                fn=answer,
                cache_examples=False,
            )

        # ── About ───────────────────────────────────────────────────────
        with gr.Accordion("📖 Về dự án", open=False):
            gr.Markdown(
                textwrap.dedent("""
                **Dự án VQA Món Ăn Việt Nam** — Cuối kỳ Môn Học Sâu

                | Cấu hình | Mô tả |
                |---|---|
                | A1 | EfficientNet-B4 + BiLSTM + CoAttention + **LSTM Decoder** |
                | A2 | EfficientNet-B4 + BiLSTM + CoAttention + **Transformer Decoder** |
                | B1 | BLIP-VQA-base zero-shot (vi→en) |
                | B2 | BLIP-VQA-base fine-tuned + LoRA |

                **Metrics:** VQA Exact Match · BLEU · ROUGE-L · METEOR · BERTScore
                """)
            )

        # ── Wiring ──────────────────────────────────────────────────────
        btn_ask.click(
            fn=answer,
            inputs=[inp_image, inp_question, inp_model, inp_beam],
            outputs=[out_answer, out_model_info, out_echo],
        )
        # Enter để submit
        inp_question.submit(
            fn=answer,
            inputs=[inp_image, inp_question, inp_model, inp_beam],
            outputs=[out_answer, out_model_info, out_echo],
        )

    return demo


def _find_example_images(base_dirs=("Dataset/Test", "Dataset/Validate", "Dataset/Train"),
                         exts=(".jpg", ".jpeg", ".png")):
    """Thu thập vài ảnh mẫu từ thư mục Dataset."""
    found = []
    for base in base_dirs:
        if not os.path.isdir(base):
            continue
        for root, _, files in os.walk(base):
            for f in files:
                if any(f.lower().endswith(e) for e in exts):
                    found.append(os.path.join(root, f))
                    if len(found) >= 8:
                        return found
    return found


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="VQA Vietnamese Food Demo")
    p.add_argument("--model_A1", default=None, help="Path to A1 checkpoint (.pt)")
    p.add_argument("--model_A2", default=None, help="Path to A2 checkpoint (.pt)")
    p.add_argument("--model_B1", action="store_true", help="Load BLIP zero-shot (B1)")
    p.add_argument("--model_B2", default=None, help="Path to B2 fine-tuned dir")
    p.add_argument("--img_base", default=None, help="Base dir chứa ảnh (nếu CSV dùng path cũ)")
    p.add_argument("--port",   type=int, default=7860)
    p.add_argument("--share",  action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    models_dict: dict = {}

    if args.model_A1 and os.path.isfile(args.model_A1):
        print("[Demo] Loading A1 (LSTM)...")
        try:
            m, qv, av = load_model_A(args.model_A1, "lstm")
            models_dict["A1 — LSTM Decoder"] = (m, qv, av)
            print("  ✓ A1 loaded")
        except Exception as e:
            print(f"  ✗ A1 failed: {e}")

    if args.model_A2 and os.path.isfile(args.model_A2):
        print("[Demo] Loading A2 (Transformer)...")
        try:
            m, qv, av = load_model_A(args.model_A2, "transformer")
            models_dict["A2 — Transformer Decoder"] = (m, qv, av)
            print("  ✓ A2 loaded")
        except Exception as e:
            print(f"  ✗ A2 failed: {e}")

    if args.model_B1:
        print("[Demo] Loading B1 (BLIP zero-shot)...")
        try:
            models_dict["B1 — BLIP Zero-shot"] = load_model_B1()
            print("  ✓ B1 loaded")
        except Exception as e:
            print(f"  ✗ B1 failed: {e}")

    if args.model_B2 and os.path.isdir(args.model_B2):
        print("[Demo] Loading B2 (BLIP fine-tuned)...")
        try:
            models_dict["B2 — BLIP Fine-tuned"] = load_model_B(args.model_B2)
            print("  ✓ B2 loaded")
        except Exception as e:
            print(f"  ✗ B2 failed: {e}")

    if not models_dict:
        print("\n[Demo] ⚠️  Không tìm thấy checkpoint nào.")
        print("  → Chạy placeholder mode (UI hiển thị nhưng không trả lời được)")
        models_dict = {k: None for k in MODEL_INFO}

    demo = build_gradio_app(models_dict)
    print(f"\n[Demo] Khởi động tại http://localhost:{args.port}")
    demo.launch(
        server_port=args.port,
        share=args.share,
        show_error=True,
        inbrowser=True,
    )


if __name__ == "__main__":
    main()
