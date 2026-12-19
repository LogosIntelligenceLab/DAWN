"""Construct the DAWN training editor from the base InstructPix2Pix checkpoint."""
from starVLA.model.modules.image_model import InstructPix2PixFeatureEditor


def load_editor():
    return InstructPix2PixFeatureEditor(action_query_dim=2560, use_lora=True,
                                        lora_rank=8, lora_alpha=16).eval()


if __name__ == "__main__":
    print("Editor parameters:", sum(p.numel() for p in load_editor().parameters()))
