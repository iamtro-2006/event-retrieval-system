import copy
import unittest
import numpy as np
from src.object_extraction.schema import summarize, validate
from src.object_extraction.colors import extract_colors


class ObjectTests(unittest.TestCase):
    def test_histogram_keeps_disconnected_regions_and_normalizes_top_three(self):
        image = np.full((12, 12, 3), 255, dtype=np.uint8)
        mask = np.zeros((12, 12), dtype=bool)
        for row, size, rgb in [
            (0, 8, [210, 40, 40]),
            (3, 8, [35, 90, 200]),
            (6, 4, [128, 128, 128]),
            (11, 2, [0, 0, 0]),
        ]:
            mask[row, -size:] = True
            image[row, -size:] = rgb
        primary, colors = extract_colors(image, mask)
        self.assertEqual(primary, "blue")
        self.assertEqual(colors, [
            {"name": "blue", "ratio": 0.4},
            {"name": "red", "ratio": 0.4},
            {"name": "gray", "ratio": 0.2},
        ])

    def test_count_is_per_instance_and_zero_is_explicit(self):
        objects = [{'id': i, 'label': 'car', 'primary_color': c, 'score': .9, 'bbox': [0,0,10,10],
                    'mask':f'masks/V3C/00001/000003/{i}.png', 'colors':[{'name':c,'ratio':1.}]}
                   for i,c in enumerate(['red','red','blue'])]
        counts = summarize(objects, ['car','person'])
        self.assertEqual(counts, [{'label':'car','total':3,'colors':{'red':2,'blue':1}},
                                  {'label':'person','total':0,'colors':{}}])
        document = {'dataset':'V3C','video_id':'00001','keyframe_id':3,'frame_idx':25,'timestamp_sec':1.,
                    'image_size':{'width':30,'height':30},'objects':objects,'counts':counts}
        validate(document)
        bad = copy.deepcopy(document)
        bad['counts'][0]['total'] = 2
        with self.assertRaises(ValueError): validate(bad)
        bad = copy.deepcopy(document)
        bad['objects'][0]['mask'] = 'masks/V3C/00002/000003/0.png'
        with self.assertRaises(ValueError): validate(bad)
        objects.append(dict(objects[0]))
        with self.assertRaises(ValueError): validate(document)

    def test_color_uses_mask_not_background(self):
        image = np.zeros((30,30,3),dtype=np.uint8)
        image[:] = [0,0,255]
        image[10:20,10:20] = [255,0,0]
        mask = np.zeros((30,30),dtype=bool)
        mask[10:20,10:20] = True
        name, colors = extract_colors(image, mask)
        self.assertEqual(name, 'red')
        self.assertEqual(colors, [{'name':'red','ratio':1.}])
        self.assertEqual(extract_colors(image, mask & False)[0], 'unknown')

if __name__ == '__main__': unittest.main()
