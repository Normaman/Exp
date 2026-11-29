import csv
import pytest

from experiments.soft_tksa_test_suite import migrate_saved_standard, STANDARD
from utils.evaluation_progress import atomic_json
from types import SimpleNamespace
from experiments.soft_tksa_test_suite import gopro_scope, arguments


def test_import_preserves_source_and_copies_png(tmp_path):
    source,dest=tmp_path/'source',tmp_path/'dest'
    source.mkdir()
    png=source/'a.png';png.write_bytes(b'preserved image')
    full=dict(tasks=[*STANDARD,'deblur'],inventory_sha256='full',save_images=True,checkpoint_sha256='same')
    target={**full,'tasks':STANDARD,'inventory_sha256':'standard'}
    atomic_json(source/'evaluation_manifest.json',full)
    with (source/'per_image_metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['dataset','input','target','restored','psnr','ssim'])
        writer.writeheader();writer.writerow(dict(dataset='enhance_lol',input='a',target='b',restored=str(png),psnr=23,ssim=.8))
    assert migrate_saved_standard(source,dest,full,target)==1
    assert png.read_bytes()==(dest/'restored_images/enhance_lol/a.png').read_bytes()
    assert migrate_saved_standard(source,dest,full,target)==0


def test_import_rejects_changed_checkpoint(tmp_path):
    source=tmp_path/'source';source.mkdir()
    full=dict(tasks=[*STANDARD,'deblur'],inventory_sha256='full',checkpoint_sha256='old')
    target={**full,'tasks':STANDARD,'checkpoint_sha256':'new'}
    with pytest.raises(RuntimeError,match='checkpoint'):
        migrate_saved_standard(source,tmp_path/'dest',full,target)


def test_full_gopro_uses_all_pairs_and_separate_destination(tmp_path):
    args=SimpleNamespace(data_root=tmp_path/'data',output=tmp_path/'output',
                         ckpt=tmp_path/'weights.ckpt',gopro_full=True)
    for folder in ('input','target'):
        directory=args.data_root/'deblur/gopro'/folder
        directory.mkdir(parents=True)
        for name in ('a.png','b.png','c.png'):
            (directory/name).touch()
    root,name,count=gopro_scope(args)
    assert (root,name,count)==(args.data_root,'gopro-full',3)
    argv=arguments(args,['deblur'],root,name)
    assert argv[argv.index('--max-images')+1]=='0'
    args.gopro_full=False
    assert gopro_scope(args)==(args.output/'sample_data','gopro-random100-seed20261020',100)
