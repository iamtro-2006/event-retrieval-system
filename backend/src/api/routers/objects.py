"""Object annotation/media serialization; storage is accessed through the facade."""
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, Response
from src.api.legacy.deps import get_dataset_resources

router = APIRouter(tags=['objects'])


def mask_overlay(document, dataset, video, frame):
    """Serialize only relevant instances; PNGs load when the global toggle is on."""
    return {'image_size': document['image_size'], 'objects': [
        {**{k: obj[k] for k in ('id', 'label', 'primary_color', 'bbox', 'score')},
         'mask_url': f'/api/object-masks/{dataset}/{video}/{frame}/{obj["id"]}',
         **({"mask_index": obj["mask_index"]} if "mask_index" in obj else
            {"mask_rel_path": f'{dataset.upper()}/{video}/{frame:06d}/{obj["id"]}.png'})}
        for obj in document['objects']]}

@router.get('/api/objects/{dataset}/{video}/{frame}')
def annotations(dataset: str, video: str, frame: int, request: Request):
    system, _, _ = get_dataset_resources(request, dataset)
    try:
        document = system.object_annotations(video, frame)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    if document is None:
        raise HTTPException(404, 'Object annotations are not available for this keyframe')
    for obj in document['objects']:
        obj['mask_url'] = f'/api/object-masks/{dataset}/{video}/{frame}/{obj["id"]}'
        if "mask_index" in obj:
            continue
        obj['mask_rel_path'] = f'{dataset.upper()}/{video}/{frame:06d}/{obj["id"]}.png'
    return document

@router.get('/api/object-masks/{dataset}/{video}/{frame}/{instance}')
def mask(dataset: str, video: str, frame: int, instance: int, request: Request):
    system, _, _ = get_dataset_resources(request, dataset)
    try:
        path = system.object_mask(video, frame, instance)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    if path is None:
        raise HTTPException(404, 'Mask is not available')
    if isinstance(path, bytes):
        return Response(path, media_type="image/png")
    return FileResponse(path, media_type="image/png")
