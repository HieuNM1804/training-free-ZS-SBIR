"""Verify and record the completed Kaggle diagnostic; no local model execution."""
from pathlib import Path
import hashlib
import json
import zipfile

ROOT = Path('docs/results/subspace-alignment-v1')
REVIEW = Path('research/clip_training_free_review')
EXPECTED = '78aaa7f581d9cea3d20ffe39056ee9bac36b05724684b33711764e39d4502006'
CONDITIONS = ['native_posterior', 'raw_image', 'text_linear_inductive',
              'text_tangent_inductive', 'gallery_rotation_transductive',
              'separate_rotations_transductive']


def write(path, value):
    path.write_bytes((json.dumps(value, indent=2, ensure_ascii=False) + '\n').encode('utf-8'))


def main():
    archive = ROOT / 'evidence.zip'
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == EXPECTED
    reports = []
    with zipfile.ZipFile(archive) as z:
        manifest = json.loads(z.read('manifest.json'))
        assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in z.namelist())
        assert all(hashlib.sha256(z.read(n)).hexdigest() == h for n, h in manifest.items())
        assert json.loads(z.read('subspace-alignment-v1/pipeline.json'))['phase'] == 'complete'
        for split in ['sketchy_1', 'sketchy_2', 'tuberlin']:
            r = json.loads(z.read('subspace-alignment-v1/' + split + '.json'))
            assert r['sampled_queries'] == 1024 and not r['full_benchmark']
            assert r['rank'] == 50 and r['vocabulary'] == 601
            assert [x['condition'] for x in r['results']] == CONDITIONS
            assert max(r['controls'].values()) < 1e-10
            assert not r['population_dependent_variants_eligible_for_final_method']
            for row in r['results']:
                assert row['inductive'] == (not row['condition'].endswith('_transductive'))
            reports.append(r)
            write(ROOT / (split + '.json'), r)
        write(ROOT / 'manifest.json', manifest)
    finding = ('Fixed text projections improve raw image cosine but remain below native posterior on all three diagnostic splits. '
               'Separate sketch/photo population rotations improve over a common rotation, but only exceed native posterior on Sketchy-Ext-2 and are ineligible for inductive inference. '
               'For a fixed tangent basis, normalized log-map projection equals direct projection to within 5.3e-15; the scalar log-map factor cannot explain ranking changes. '
               'Duplicating a fixed gallery item changes unchanged-pair scores substantially, confirming population dependence. Reject promotion and do not tune rank on these outcomes.')
    record = dict(id='subspace-alignment-v1', evaluation_scope='diagnostic',
        description='Fixed rank50 linear and tangent public-text subspaces, with raw-image and native-posterior controls; common and separate visual-population rotations are diagnostic only.',
        finding=finding, evidence_directory=str(ROOT).replace('\\', '/'), evidence_sha256=EXPECTED,
        results_by_split=reports)
    write(ROOT / 'summary.json', record)
    inventory_path = REVIEW / 'goal-experiment-inventory.json'
    inventory = json.loads(inventory_path.read_text(encoding='utf-8'))
    prior = [x for x in inventory['experiments'] if x['id'] == record['id']]
    assert not prior, 'Already archived; do not double-count'
    inventory['experiments'].append(record)
    inventory['completed_groups'] = len(inventory['experiments'])
    inventory['diagnostic_groups'] = sum(x['evaluation_scope'] == 'diagnostic' for x in inventory['experiments'])
    assert inventory['completed_groups'] == 25 and inventory['diagnostic_groups'] == 24
    write(inventory_path, inventory)
    current_path = REVIEW / 'current-report.json'
    current = json.loads(current_path.read_text(encoding='utf-8'))
    current['active_research']['completed_since_goal'].append(record['id'])
    current['active_research']['latest_diagnostic'] = 'subspace-alignment-v1 completed; no consistent improvement over native posterior'
    current['active_research']['next'] = 'Test whether the diagnosed alignment effect is explained by domain offsets, candidate norms or class composition before proposing an inductive replacement. Review existing gap/readout analyses and avoid another unconstrained rank sweep.'
    current['latest_diagnostic_result'] = dict(name=record['id'], full_benchmark=False,
        reports=reports, decision=finding, goal_achieved=False)
    write(current_path, current)
    print('VERIFIED_AND_ARCHIVED', EXPECTED, inventory['completed_groups'])


if __name__ == '__main__':
    main()
