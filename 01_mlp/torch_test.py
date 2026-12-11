from torch_model import *
from torch import nn, optim
import time

def finalize(m, x, y, dna):
    
    n_inputs = x.shape[1]
    m.add_layer(nn.Linear(n_inputs, dna["neu_layer"]))
    m.add_layer(nn.ReLU())
    neu_layer = dna["neu_layer"]
    last_layer = dna["neu_layer"]

    for i in range(dna["num_layer"]):
        m.add_layer(nn.Linear(last_layer, neu_layer))
        m.add_layer(nn.BatchNorm1d(neu_layer))
        m.add_layer(nn.ReLU())
        m.add_layer(nn.Dropout(dna["drop_out_"]))
        last_layer = neu_layer
        neu_layer = neu_layer // 2 if i == dna["num_layer"] or neu_layer > 10 else neu_layer
    

    m.add_layer(nn.Linear(last_layer, 10))


    optimizer = dna["optimizer"](m.parameters(), lr=dna["learningR"], weight_decay=dna["l2"])
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=dna["epoch"]//2, gamma=0.2)
    # scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min",
    # factor=0.5,
    # patience=5,
    # min_lr=1e-7)

    m.set(
        loss=nn.CrossEntropyLoss(),
        optimizer=optimizer,
        scheduler=scheduler
    )

    return m, x, y, xt, yt
    
def mutation_all(dna):
    population = []
    for gene in dna:
        population.append(create_dna(**{gene:dna[gene]}))
    return population

def evolve(x, y, xt, yt, device):
    
    best_loss = 1
    best_acc = 0
    best_dna = None
    for generation in range(100):

        dnas = mutation_all(dna)
        population = []

        for dna in dnas:
            m = NeuralNetwork()
            print("Data converted to tensors")

            print(f"{device} is available")


            dna['epoch'] = 100
            dna['optimizer'] = optim.AdamW
            finalize(m, x, y, dna)
            print(f"Model finalized\nStarting training...\n{dna}")

            print(m)
            # allow = input('voui procedere con questa architettura?(y/n)')
            # if allow == 'n':
            #     exit(0)
            m.to(device)
            m.train_loop(x.to(device), y.to(device), dna["epoch"], device=device, batch_size=512, print_every=5)
            loss, acc = m.evaluate(xt.to(device), yt.to(device), batch_size=512)
            print(f'Loss: {loss} | Accuracy: {acc}')
            population.append([loss, acc, dna])
            if loss < best_loss:
                best_loss = loss
                best_acc = acc
                best_dna = dna

            

        population.sort(key=lambda x: x[0])
        dna = population[0][2]

    print(f'{best_dna}')
    print(f'{best_loss}')
    print(f'{best_acc}')


if __name__ == "__main__":

    dna = create_dna(num_layer=2,
                     neu_layer=512,
                     drop_out_=0.25,
                     learningR=0.008,
                     optimizer=optim.AdamW,
                     batch_size=128,
                     epoch=100,
                     l2=0.0001)

    x, y, xt, yt = data_load()
    print("Data loaded")
    x  = torch.as_tensor(x, dtype=torch.float32)
    y  = torch.as_tensor(y, dtype=torch.long)
    xt = torch.as_tensor(xt, dtype=torch.float32)
    yt = torch.as_tensor(yt, dtype=torch.long)
    m = NeuralNetwork(1)

    device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
    print("Data converted to tensors")
    print(f"{device} is available")
    finalize(m, x, y, dna)
    m.to(device)

    start = time.perf_counter()

    m.train_loop(x.to(device), y.to(device), dna["epoch"], device=device, batch_size=512, print_every=5)

    if device == "mps":
        torch.mps.synchronize()

    print(f"Training completato in {time.perf_counter() - start:.2f} secondi")

    loss, acc = m.evaluate(xt.to(device), yt.to(device), batch_size=512)
    print(f'Loss: {loss} | Accuracy: {acc}')
            