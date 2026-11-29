from kitanin.run_gm import initialize, run_gm


def run_debug(k=20, batch_real=64, eval_epochs=100, eval_seeds=(100, 101, 102), name='FashionMNIST'):
    return run_gm(name=name, ipc=1, k=k, epochs=eval_epochs, seeds=(42,),
                  eval_seeds=eval_seeds, batch_real=batch_real)[0]


if __name__ == '__main__':
    run_debug()
