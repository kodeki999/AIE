import sys
from pathlib import Path
from netty import *
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
import random
from model import Model
from data_processing.data_loading import *
from concurrent.futures import ProcessPoolExecutor
import copy
import pandas as pd


DATA_DIR = ROOT_DIR / 'data_processing' / 'fashion_mnist_images'


def data_load():
    x_train, y_train, x_test, y_test = preprocessing(DATA_DIR)

    x, y = shuffling(x_train, y_train)
    xt, yt = shuffling(x_test, y_test)

    return x, y, xt, yt

def create_dna(
    num_layer=None,
    neu_layer=None,
    drop_out_=None,
    learningR=None,
    optimizer=None,
    batch_size=None,
    epoch=None,
    init_weight=None,
    l2=None,
):

    opt_list = [
        Optimizer_RMSprop,
        Optimizer_AdaGrad,
        Optimizer_Adam,
        Optimizer_AdamW,
        Optimizer_SGD_mom
    ]


    numslayer = [3, 6, 8, 10, 12]
    num_neuron = [16, 32, 64, 128, 256, 512]
    batch_sizes = [8, 16, 32, 64, 128]
    epochs = [100, 150, 250, 500, 750, 1000, 2500]
    dropout = [0.1, 0.25, 0.5, 0.6]
    lr = [0.01, 0.001, 0.0001, 0.00001, 0.000001]
    init_w = [1, 0.1, 0.01, 0.001, 0.0001]
    l2_reg = [0.5, 5e-3, 5e-5, 05e-7, 5e-9]

    dna = {
        'num_layer': num_layer if num_layer is not None else random.choice(numslayer),
        'neu_layer': neu_layer if neu_layer is not None else random.choice(num_neuron),
        'drop_out_': drop_out_ if drop_out_ is not None else random.choice(dropout),
        'learningR': learningR if learningR is not None else random.choice(lr),
        'optimizer': optimizer if optimizer is not None else random.choice(opt_list),
        'batch_size': batch_size if batch_size is not None else random.choice(batch_sizes),
        'epoch': epoch if epoch is not None else random.choice(epochs),
        'init_weight': init_weight if init_weight is not None else random.choice(init_w),
        'l2': l2 if l2 is not None else random.choice(l2_reg)
    }

    return dna

def nn(x, y, xt, yt, dna):
    model = Model()
    
    
    # Add layers
    n_inputs = x.shape[1]
    model.add(Layer_Dense(n_inputs,dna["neu_layer"], weights_f_init=dna["init_weight"],
                          weight_regularizer_l2=dna["l2"], bias_regularizer_l2=dna["l2"]))
    model.add(Activation_ReLU())
    
    for _ in range(dna["num_layer"]):
        model.add(Layer_Dense(dna["neu_layer"], dna["neu_layer"], weights_f_init=dna["init_weight"], 
                              weight_regularizer_l2=dna["l2"], bias_regularizer_l2=dna["l2"]))
        model.add(Activation_ReLU())
        model.add(Layer_Dropout(rate=dna["drop_out_"]))
    
    model.add(Layer_Dense(dna["neu_layer"], 10, weights_f_init=dna["init_weight"],
                           weight_regularizer_l2=dna["l2"], bias_regularizer_l2=dna["l2"]))
    model.add(Activation_Softmax())

    # Set loss, optimizer and accuracy objects
    model.set(
    loss=Loss_CategoricalCrossentropy(),
    optimizer=dna["optimizer"](decay=5e-2, learning_rate=dna["learningR"]),
    accuracy=Accuracy_Categorical(binary=True)
    )

    # Finalize the model
    model.finalize()

    # model.load_parameters(ROOT_DIR/'par.parms')
    # Train the model
    model.train(x, y, validation_data=(xt, yt), batch_size=dna["batch_size"], epochs=dna["epoch"], print_every=5, validation_every=50, early_stop= True)
    loss, acc = model.evaluate(xt, yt)
    
    return {
        "loss": loss,
        "accuracy": acc,
        "model": model,
        "dna": dna
    }

def mutation_all(dna):
    population = []
    for gene in dna:
        population.append(create_dna(**{gene:dna[gene]}))
    return population

def mutation_one(dna):

    gene = random.choice(list(dna.keys()))

    new_dna = {
        k: v for k, v in dna.items()
        if k != gene
    }

    return create_dna(**new_dna)

def train_individual(args):
    return nn(*args)


def save_generation(results, generation, save_dir="generations"):

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    rows = []

    for i, result in enumerate(results):

        row = {
            "individual": i,
            "generation": generation,
            **result["dna"],
            "loss": result["loss"],
            "accuracy": result["accuracy"]
        }

        rows.append(row)

    df = pd.DataFrame(rows)

    filename = save_dir / f"generation_{generation}.csv"

    df.to_csv(filename, index=False)

    print(f"Generation {generation} saved: {filename}")

    return df




if __name__ == "__main__":

    from concurrent.futures import ProcessPoolExecutor
    import traceback

    # Caricamento dataset
    dnas = []
    x, y, xt, yt = data_load()


    #                  num_layer=3,
    #                  neu_layer=128,
    #                  drop_out_=0.3,
    #                  learningR=0.01,
    #                  optimizer=Optimizer_AdaGrad,
    #                  batch_size=16,
    #                  epoch=1000,
    #                  init_weight=0.01,
    #                 l2=5e-4
    # Best generation DNA: {'num_layer': 3, 'neu_layer': 128, 'drop_out_': 0.6, 
    # 'learningR': 0.01, 'optimizer': <class 'netty.Optimizer_AdaGrad'>, 
    # 'batch_size': 16, 'epoch': 100}
    dna = create_dna(num_layer=3,
                     neu_layer=128,
                     drop_out_=0.5,
                     learningR=0.05,
                     optimizer=Optimizer_Adam,
                     batch_size=32,
                     epoch=10000,
                     init_weight=0.1,
                     l2=5e-7
                     )
    arg = [x, y, xt, yt, dna]
    train = train_individual(arg)

    for res in train:
        print(f'{res} : {train[res]}')


    # POPULATION_SIZE = 7
    # GENERATIONS = 10
    # MAX_WORKERS = 8

    # for _ in range(POPULATION_SIZE):
    #     dnas.append([x, y, xt, yt, create_dna()])

    # best_global = None

    # for generation in range(GENERATIONS):

    #     print(f"\n========== GENERATION {generation + 1} ==========")

    #     # Training parallelo
    #     results = []

    #     with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
    #         futures = [
    #             executor.submit(train_individual, dna)
    #             for dna in dnas
    #         ]

    #         for future in futures:
    #             try:
    #                 result = future.result()
    #                 results.append(result)

    #             except Exception:
    #                 traceback.print_exc()

    #     # Controllo che almeno un individuo sia stato allenato
    #     if not results:
    #         raise RuntimeError(
    #             "Nessun individuo è stato allenato correttamente."
    #         )

    #     # Salvataggio risultati
    #     save_generation(results, generation + 1)

    #     # Migliore individuo della generazione
    #     best = min(results, key=lambda r: r["loss"])

    #     print("Best generation loss:", best["loss"])
    #     print("Best generation accuracy:", best["accuracy"])
    #     print("Best generation DNA:", best["dna"])

    #     # Aggiornamento migliore globale
    #     if best_global is None or best["loss"] < best_global["loss"]:
    #         best_global = best

    #     print("Best global loss:", best_global["loss"])

    #     # Generazione nuova popolazione
    #     dnas = [
    #         [x, y, xt, yt, mutation_one(best_global["dna"])]
    #         for _ in range(POPULATION_SIZE)
    #     ]

    # # Salvataggio modello migliore
    # model = best_global["model"]
    # model.save(ROOT_DIR / "par.model")





        



# loss, acc = nn()


# loss, acc = model.evaluate(xt, yt)
# print(f'loss: {loss} | accuracy: {acc}')
# model.save_parameters(ROOT_DIR / 'par.parms')

# model.save(ROOT_DIR / 'par.model')
# m = Model.load(ROOT_DIR / 'par.model')
# loss, acc = m.evaluate(xt, yt)
# print(f'loss: {loss} | accuracy: {acc}')


# y_pred = m.predict(xt)
# for y in y_pred[0]: 
#     print(np.argmax(y))
