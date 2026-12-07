"""flower-tutorial: A Flower / PyTorch app."""
import numpy as np
import torch, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from flwr.app import ArrayRecord, ConfigRecord, Context
from flwr.serverapp import Grid, ServerApp
#from flwr.serverapp.strategy import FedAvg
from .task import Net
from .flower_tutorialSTRGY import VdbQdrantFilteredFedAvg

#from flwr.serverapp.strategy import FedMedian

'''
class AttackAwareCWM(FedMedian):
    def __init__(self, bootstrap_rounds=5, **kwargs):
        super().__init__(**kwargs)
        self.bootstrap_rounds = bootstrap_rounds
        self.eval_history = []
        self.detection_history = []
        self.train_loss_history = []

    def configure_train(
        self, server_round, arrays, train_config, grid
    ):
        round_config = ConfigRecord({
            **dict(train_config),
            "server_round": server_round,
            "attack_active": server_round > self.bootstrap_rounds,
        })

        return super().configure_train(
            server_round,
            arrays,
            round_config,
            grid,
        )

    def aggregate_train(self, server_round, replies):
        replies_list = list(replies)

        for msg in replies_list:
            if "metrics" not in msg.content:
                continue

            metrics = dict(msg.content["metrics"])
            cid = int(metrics["client_id"])
            completed = int(metrics.get("epochs_completed", 0))

            for epoch in range(1, completed + 1):
                key = f"epoch_{epoch}_loss"
                if key in metrics:
                    self.train_loss_history.append(
                        (server_round, cid, epoch, float(metrics[key]))
                    )

        print(
            f"[Round {server_round}] CWM aggregation | "
            f"attack_active={server_round > self.bootstrap_rounds} | "
            f"received={len(replies_list)} updates"
        )

        return super().aggregate_train(server_round, replies_list)

    def aggregate_evaluate(self, server_round, replies):
        result = super().aggregate_evaluate(server_round, replies)

        if result is not None:
            metrics = dict(result)
            if "eval_acc" in metrics and "eval_loss" in metrics:
                self.eval_history.append((
                    server_round,
                    float(metrics["eval_loss"]),
                    float(metrics["eval_acc"]),
                ))

        return result

'''
'''
from flwr.serverapp.strategy import Krum
class AttackAwareKrum(Krum):
    def __init__(self, bootstrap_rounds=5, **kwargs):
        super().__init__(**kwargs)
        self.bootstrap_rounds = bootstrap_rounds
        self.eval_history = []
        self.selected_clients = []

    def configure_train(
        self, server_round, arrays, train_config, grid
    ):
        config = ConfigRecord({
            **dict(train_config),
            "server_round": server_round,
            "attack_active": (
                server_round > self.bootstrap_rounds
            ),
        })

        return super().configure_train(
            server_round, arrays, config, grid
        )

    def aggregate_train(self, server_round, replies):
        arrays, metrics = super().aggregate_train(
            server_round, replies
        )

        if arrays is not None and metrics is not None:
            cid = int(round(float(metrics["client_id"])))
            self.selected_clients.append((server_round, cid))

            print(
                f"[KRUM] Round {server_round} "
                f"| Selected Client: {cid} "
                f"| Malicious: {cid == 4 and server_round > self.bootstrap_rounds}"
            )

        return arrays, metrics

    def aggregate_evaluate(self, server_round, replies):
        metrics = super().aggregate_evaluate(
            server_round, replies
        )

        if metrics is not None:
            m = dict(metrics)
            if "eval_acc" in m and "eval_loss" in m:
                self.eval_history.append((
                    server_round,
                    float(m["eval_loss"]),
                    float(m["eval_acc"]),
                ))

        return metrics
'''
# Create ServerApp
app = ServerApp()

@app.main()
def main(grid: Grid, context: Context) -> None:
    """Main entry point for the ServerApp."""

    # Read run config
    fraction_train: float = context.run_config["fraction-train"] # what fraction of clients selected to tran
    num_rounds: int = context.run_config["num-server-rounds"]
    lr: float = context.run_config["lr"] # lr controls how large each training update is

    # Load global model
    global_model = Net()
    ckpt_path = "final_model_fashion_mnist.pt"
    if os.path.exists(ckpt_path):
        print(f"[Checkpoint] Loading {ckpt_path} to resume training")
        # dictionary containing model params(weight,biases)
        state_dict = torch.load(ckpt_path, map_location="cpu")
        # use saved weights as current params
        global_model.load_state_dict(state_dict)
    else:
        print("[Checkpoint] No checkpoint found, starting fresh")
    arrays = ArrayRecord(global_model.state_dict())# takes model weights and wraps them in flower

    strategy = VdbQdrantFilteredFedAvg(
        fraction_train=fraction_train,
        drop_fraction=0.1,             
        qdrant_url="http://localhost:6333",
        collection="fl_updates_mnist_noniid_fresh1",
        #collection="fl_updates_fashion_mnist",
        top_k=10,# when comparing updates check 10 most similiar vectors
        bootstrap_rounds= 15, # first five rounds as baseline phase
    )
    #strategy = AttackAwareKrum(
    #fraction_train=fraction_train,
    #num_malicious_nodes=1,
    #bootstrap_rounds=5,
#)
    #strategy = AttackAwareCWM(
    #fraction_train=fraction_train,
    #bootstrap_rounds=5,
#)
    result = strategy.start(
        grid=grid,
        initial_arrays=arrays, # provides intial global model weights
        train_config=ConfigRecord({"lr": lr}), # sends training config to clients
        num_rounds=num_rounds,
    )
    # Save trained global model checkpoint
    state_dict = result.arrays.to_torch_state_dict()
    torch.save(state_dict, ckpt_path)

    print(f"[Checkpoint] Saved model to {ckpt_path}")
    
    print("DEBUG eval_history:", strategy.eval_history)
    #print("DEBUG detection_history:", strategy.detection_history)
    #print("DEBUG train_loss_history:",strategy.train_loss_history)
    # check if have data
    if strategy.eval_history:

    # Accuracy plot3, _ means ignore, only want round number 
        eval_rounds = [r for r, _, _ in strategy.eval_history] # loops each tuple in eval hitory
        accs = [a for _, _, a in strategy.eval_history] # extracts accuracy value from eahc tuple

        plt.figure(figsize=(6, 4))
        plt.plot(eval_rounds, accs, marker="o", label="Model Accuracy")
        plt.xlabel("Communication Round")
        plt.ylabel("Accuracy")
        plt.ylim(0, 1) 
        # show rounds as whole numbers
        plt.xticks(range(1, num_rounds + 1))
        # show accuracy as 80,85,90,95,100
        plt.yticks(np.arange(0, 1.01, 0.10))
       #plt.yticks([0.80, 0.85, 0.90, 0.95, 1.00], ["0.80", "0.85", "0.90", "0.95", "1.00"])
        plt.title("Accuracy Across Rounds")
        plt.grid(True)
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig("accuracy_rounds.png", dpi=300)
        print("Saved accuracy_rounds.png")
    
    #  Poisoned detections plot (BAR CHART)
    # Build a dict {round: hit} so we can fill missing rounds with 0
        det_map = {}

    # Expected: [(round, hit), ...] where hit is 0/1 (or >0),checks if det_hist is a list
        if isinstance(strategy.detection_history, list) and len(strategy.detection_history) > 0:
            first = strategy.detection_history[0] # stores first item

        # list of tuples, 
            if isinstance(first, (tuple, list)) and len(first) >= 2: # check if first entry is tuple
                for r, h in strategy.detection_history:
                    det_map[int(r)] = int(h>0) # converst value to 0 or 1 from r,h # change >0 for 1 poisoned client
                    # if h >0 true then 1 if h >0 false then 0

        #  plain list like [0,1,0,...] aligned by index (round 1 = index 0)
            else:
                for i, h in enumerate(strategy.detection_history, start=1): # creates round numbers starting from 1
                    det_map[i] = int(h > 0)

    # Force x-axis to show ALL rounds you ran
        rounds_all = list(range(1, num_rounds + 1))# creates list 
        hits_all = [det_map.get(r, 0) for r in rounds_all]# looks up if detection happened

        plt.figure(figsize=(8, 4))
        plt.bar(rounds_all, hits_all)
        plt.xticks(rounds_all)  # show every round tick (1..10 if num_rounds=10)
        plt.xlabel("Communication Round")
        plt.ylabel("Poisoned Client Detected (0/1)")
        plt.yticks([0, 1])
        plt.title(f"Poisoned Client Detection Over {num_rounds} Rounds")
        plt.ylim(0, 1) # changed for 2 poisoned clients
        plt.grid(True, axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig("poisoned_detections_bar.png", dpi=300)
        print("Saved poisoned_detections_bar.png")

        total_hits = sum(hits_all) # adds all detection values together
        print(f"Total poisoned detections: {total_hits}/{num_rounds} rounds")
    else:
        print("No eval_history found; skipping plots.")

    #  TRAINING LOSS VS LOCAL EPOCH
    if strategy.train_loss_history:

        plt.figure(figsize=(8, 5))

        client_ids = sorted(
            set(
                cid
                for _, cid, _, _
                in strategy.train_loss_history
            )
        )

        for cid in client_ids:

            client_records = [
                (round_num, epoch_num, loss)
                for round_num, client_id, epoch_num, loss
                in strategy.train_loss_history
                if client_id == cid
            ]

            epoch_numbers = sorted(
                set(
                    epoch_num
                    for _, epoch_num, _
                    in client_records
                )  
            )

            avg_losses = []

            for epoch_num in epoch_numbers:

                losses = [
                    loss
                    for _, e, loss in client_records
                    if e == epoch_num
                ]

                avg_losses.append(
                    sum(losses) / len(losses)
                )

            plt.plot(
                epoch_numbers,
                avg_losses,
                marker="o",
                label=f"Client {cid}",
            )

        plt.xlabel("Local Epoch")
        plt.ylabel("Average Training Loss")
        plt.title(
            "Training Loss Across Local Epochs"
        )

        plt.xticks(
            range(
                1,
                context.run_config["local-epochs"] + 1
            )
        )

        plt.grid(True)
        plt.legend()
        plt.tight_layout()

        plt.savefig(
            "train_loss.png",
            dpi=300,
        )

        plt.close()

        print("Saved train_loss.png")
    