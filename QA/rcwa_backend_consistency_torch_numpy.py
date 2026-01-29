import numpy as np
import torch
import meent

def consistency_check(option):
    # NumPy
    mee_np = meent.call_mee(backend=0, **option)
    res_numpy = mee_np.conv_solve()
    res_numpy_psi = res_numpy.res
    field_cell_numpy = mee_np.calculate_field(res_z=50, res_x=50)

    # PyTorch GPU
    mee_torch = meent.call_mee(backend=2, device='gpu', **option)
    res_torch = mee_torch.conv_solve()
    res_torch_psi = res_torch.res
    field_cell_torch = mee_torch.calculate_field(res_z=50, res_x=50)
    
    if isinstance(field_cell_torch, torch.Tensor):
        field_cell_torch = field_cell_torch.detach().cpu().numpy()

    check_attr = ['R_s', 'R_p', 'T_s', 'T_p', 'de_ri_s', 'de_ri_p', 'de_ri', 'de_ti_s', 'de_ti_p', 'de_ti']

    print('res_psi')
    for attr in check_attr:
        a = getattr(res_numpy_psi, attr)
        c = getattr(res_torch_psi, attr)
        if isinstance(c, torch.Tensor):
            c = c.detach().cpu().numpy()

        diff = float(np.linalg.norm(a - c) / a.size)
        print(f'{attr:10s}: {diff:.1e}')

    diff_field = float(np.linalg.norm(field_cell_numpy - field_cell_torch) / field_cell_numpy.size)
    print(f'Field     : {diff_field:.1e}')


if __name__ == '__main__':
    option1 = {'pol': 0, 'n_top': 2, 'n_bot': 1, 'theta': 12 * np.pi / 180, 'phi': 0 * np.pi / 180, 'fto': 0,
               'period': [770], 'wavelength': 777, 'thickness': [100], 'fourier_type': 0,
               'ucell': np.array([[[3, 3, 3, 3, 3, 1, 1, 1, 1, 1]], ])}

    option4 = {'psi': 10/180*np.pi, 'n_top': 1, 'n_bot': 1.5, 'theta': 30 * np.pi / 180, 'phi': 0 * np.pi / 180,
               'fto': [10, 10],
               'period': [200, 600], 'wavelength': 1000, 'thickness': [100, 111, 222, 102, 44], 'fourier_type': 0,
               'enhanced_dfs': True,
               'ucell': np.random.rand(5, 20, 20)*3+1, }

    ucell6 = [
        # layer 1
        [3, [
             ['rectangle', 0+1000, 410+1000, 160, 80, 4, 0, 0, 0],  # obj 1
             ['ellipse', 0+1000, -10+1000, 160, 80, 4, 1, 20, 20],  # obj 2
             ['rectangle', 120+1000, 500+1000, 80, 160, 4, 1, 5, 5],  # obj 3
             ['ellipse', -400+1000, -700+1000, 80, 160, 4, 0.4, 20, 20],  # obj 4
         ], ],
        # layer 2
        [3.1 - 1j, [
             ['rectangle', 0+240, 120+240, 160, 80, 4, 0, 10, 10],  # obj 1
             ['ellipse', 0+240, -120+240, 160, 80, 4, 0, 20, 20],  # obj 2
             ['ellipse', 120+240, 0+240, 80, 160, 4, 0.4, 20, 20],  # obj 3
             ['rectangle', -120+240, 0+240, 80, 160, 4+3j, 1, 10, 10],  # obj 4
         ], ],
    ]
    option6 = {'pol': 0, 'n_top': 2, 'n_bot': 2, 'theta': 2 * np.pi / 180, 'phi': 10 * np.pi / 180, 'fto': [5, 5],
               'period': [770], 'wavelength': 777, 'thickness': [100, 90], 'fourier_type': 0,
               'ucell': ucell6}

    cands = [option1, option4, option6]
    for i, case in enumerate(cands):
        print(f'\n--- Case {i+1} ---')
        consistency_check(case)
