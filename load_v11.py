"""Read exact full-study samples without loading all fields into memory."""
import sys
import h5py
import numpy as np

def potential(h, device):
    """Map an HDF5 device row to the matrix of nodes by bias steps."""
    lo, hi = h['field_offsets'][device:device+2]  # Flat field window.
    a, b = h['node_offsets'][device:device+2]    # Node window.
    return h['Potential'][lo:hi].reshape(int(b-a), -1)

if __name__ == '__main__':
    with h5py.File(sys.argv[1], 'r') as h:  # Read-only HDF5 handle.
        assert str(h.attrs['split_version']) == '1.1'
        pairs = h['paper/training_pairs'][:]  # Device rows and zero-based steps.
        train = h['splits/train'][:]          # Full training pool.
        assert pairs.shape == (60000, 2) and train[pairs[:, 0]].all()
        seen = set()
        for key in ('calibration','test_interp','test_geom','test_mat','test_hard'):
            ids = h['paper'][key][:]  # Ordered sample from the corresponding pool.
            assert len(ids) == (1000 if key == 'calibration' else 500)
            assert h['splits'][key][:][ids].all() and not train[ids].any()
            if key != 'calibration':
                seen.update(ids.tolist())  # Test masks can overlap.
            psi = potential(h, int(ids[0]))[:, -1]  # Last converged bias.
            assert np.isfinite(psi).all()
            print(key, len(ids), 'first endpoint shape', psi.shape)
        assert len(seen) == 1986
