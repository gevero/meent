import torch
import meent

def run():
    # backend=2 is torch
    rcwa_options = dict(backend=2, thickness=[205, 100000], period=[300, 300],
                        fto=[3, 0],
                        n_top=1, n_bot=1,
                        wavelength=900,
                        pol=0.5,
                        device='gpu', # Force GPU
                        )

    si = 3.638751670074983
    sio2 = 1.4518-0j
    si3n4 = 2.0056-0j

    ucell = [
        # layer 1
        [si3n4,
            [
                # obj 1
                ['rectangle', 50, 150, 31, 300, si, 0, 0, 0],
                # obj 2
                ['rectangle', 200, 150, 49.5, 300, si, 0, 0, 0],
            ],
        ],
        # layer 2
        [si,
         []
        ],
    ]

    mee = meent.call_mee(**rcwa_options)
    mee.ucell = ucell

    print("Starting conv_solve...")
    result = mee.conv_solve()
    print("conv_solve finished.")

    result_given_pol = result.res
    de_ri, de_ti = result_given_pol.de_ri, result_given_pol.de_ti

    print(f"DE_RI sum: {de_ri.sum()}")
    print(f"DE_TI sum: {de_ti.sum()}")
    print(f"Total sum: {de_ri.sum() + de_ti.sum()}")
    return


if __name__ == '__main__':
    run()
