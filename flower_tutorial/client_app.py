"""flower-tutorial: A Flower / PyTorch app."""
import torch
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from flower_tutorial.task import Net, load_data
from flower_tutorial.task import test as test_fn
from flower_tutorial.task import train as train_fn

# Flower ClientApp
app = ClientApp()

@app.train()

def train(msg: Message, context: Context):
    """Train the model on local data."""

    # Load the model and initialize it with the received weights
    model = Net()
    # loads server sent model params into clients model
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device) 

    # Load the data
    partition_id = context.node_config["partition-id"]# gets current clients ID
    num_partitions = context.node_config["num-partitions"]
    #calls load_data function and loads data for client
    server_round = int(
    msg.content["config"].get("server_round",0)
    )

    attack_active = bool(
    msg.content["config"].get("attack_active",False)
    )

    trainloader, _ = load_data(partition_id, num_partitions,attack_active=attack_active)

    # Call the training function
    train_loss, epoch_losses = train_fn(
        model,
        trainloader,
        context.run_config["local-epochs"],
        msg.content["config"]["lr"],
        device,
        verbose=(partition_id == 0),
    )

    # After local training the model now has updated weights
    model_record = ArrayRecord(model.state_dict())
    # creates python dict containing metrics and clients training
    metrics = {
        "client_id": partition_id, # stores which client produced this update
        "train_loss": train_loss, # stores clients train loss
        "num-examples": len(trainloader.dataset), # how many training examples client used
        "epochs_completed": len(epoch_losses),
    }
    max_epochs = int(context.run_config["local-epochs"])

    for epoch_num in range(1, max_epochs + 1):
        if epoch_num <= len(epoch_losses):
            metrics[f"epoch_{epoch_num}_loss"] = float(
                epoch_losses[epoch_num - 1]
            )
        else:
            metrics[f"epoch_{epoch_num}_loss"] = float(
                epoch_losses[-1]
            )
    # converts mertrics dictionary into flower metricrecord
    metric_record = MetricRecord(metrics)
    # builds actual reply content
    content = RecordDict({"arrays": model_record, "metrics": metric_record})
    # sends message back to server
    return Message(content=content, reply_to=msg)

@app.evaluate()

def evaluate(msg: Message, context: Context):
    """Evaluate the model on local data."""

    # Load the model and initialize it with the received weights
    model = Net()
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # Load the data
    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]
    # loads local data ignore training loader
    _, valloader = load_data(partition_id, num_partitions)
   
    # Call the evaluation function
    eval_loss, eval_acc = test_fn(
        model,
        valloader,
        device,
    )
    # Construct and return reply Message
    metrics = {
        #
        "client_id": partition_id, 
        "eval_loss": eval_loss,
        "eval_acc": eval_acc,
        "num-examples": len(valloader.dataset),
    }
    metric_record = MetricRecord(metrics)
    content = RecordDict({"metrics": metric_record})
    return Message(content=content, reply_to=msg)
