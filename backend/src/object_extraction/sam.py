"""SAM3 adapter. Text cache belongs to this immutable model instance."""
import numpy as np
import torch


class SamExtractor:
    def __init__(self, labels, checkpoint=None, device='cuda:0', threshold=.35, minimum_mask_pixels=16, duplicate_mask_iou=.9):
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor
        self.labels = list(dict.fromkeys(labels))
        self.device = device
        self.minimum_mask_pixels = minimum_mask_pixels
        self.duplicate_mask_iou = duplicate_mask_iou
        self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.model = build_sam3_image_model(device='cpu', checkpoint_path=checkpoint,
            load_from_HF=checkpoint is None, enable_inst_interactivity=False, compile=False).to(device).eval()
        self.processor = Sam3Processor(self.model, device=device, confidence_threshold=threshold)
        self.text = {}
        with torch.inference_mode(), torch.autocast('cuda', dtype=self.dtype):
            for label in self.labels:
                self.text[label] = {k: v.detach() for k, v in self.model.backbone.forward_text([label], device=device).items()}

    def extract(self, image):
        with torch.inference_mode(), torch.autocast('cuda', dtype=self.dtype):
            state = self.processor.set_image(image)
            for label in self.labels:
                kept = []
                self.processor.reset_all_prompts(state)
                state['backbone_out'].update(self.text[label])
                state['geometric_prompt'] = self.model._get_dummy_prompt()
                output = self.processor._forward_grounding(state)
                for box, score, mask in zip(output['boxes'], output['scores'], output['masks']):
                    mask = mask.detach().cpu().numpy().squeeze().astype(bool)
                    if mask.sum() < self.minimum_mask_pixels:
                        continue
                    # Suppress only near-identical masks of the same concept.
                    if any(r['label'] == label and (mask & r['mask']).sum() / max(1, (mask | r['mask']).sum()) >= self.duplicate_mask_iou for r in kept):
                        continue
                    detection = {'label': label, 'score': float(score.float().cpu()),
                        'bbox': box.float().cpu().tolist(), 'mask': mask}
                    kept.append(detection)
                    yield detection
