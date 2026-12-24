import argparse
from src.retrieval.objects import build_index

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', required=True)
    p.add_argument('--dataset', choices=['v3c', 'lhe', 'mvk'], required=True)
    p.add_argument('--recreate', action='store_true', help='Replace the generated object index for this dataset')
    a = p.parse_args()
    print('Indexed frames:', build_index(a.data_root, a.dataset, recreate=a.recreate))
