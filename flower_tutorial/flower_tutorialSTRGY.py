from __future__ import annotations
from qdrant_client import QdrantClient
from typing import Iterable, Optional, Tuple, List
import chromadb
import numpy as np
from flwr.serverapp import Grid
from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord
from flwr.serverapp.strategy import FedAvg
from .flower_tutorialVDB import embed_update
from qdrant_client.models import VectorParams, Distance
from qdrant_client.models import PointStruct, Filter, FieldCondition, Range
import torch, os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from flwr.app import MetricRecord
import faiss
faiss.omp_set_num_threads(1)


class VdbQdrantFilteredFedAvg(FedAvg):
    def __init__( 
        self,
        fraction_train: float,
        drop_fraction: float,
        qdrant_url: str = "http://localhost:6333",
        collection: str = "fl_updates",
        top_k: int = 10,
        bootstrap_rounds: int = 5,
    ) -> None:
        # pass fraction train so base strategy knows how many clientes to sample each round
        super().__init__(fraction_train=fraction_train)
        #stores faction of clients to drop after scoring
        self.drop_fraction = float(drop_fraction)
        self.collection = collection
        # how many historical neighbors to retrieve from Qdrant
        self.top_k = int(top_k)
        # how many early rounds use bootsrap behavior
        self.bootstrap_rounds = int(bootstrap_rounds)
       

        # FAISS variables
        self.faiss_index = None
        self.faiss_vectors = []
        # CHROMA
        self.chroma_client = chromadb.PersistentClient(
            path="./chroma_storage_fashion_mnist"
            #path="./chroma_storage_mnist"
        )
        self.chroma_collection = (
            self.chroma_client.get_or_create_collection(
                name="fl_updates_chroma_fashion_mnist"
                #name="fl_updates_chroma_mnist"
            )
        )

        # capture W_global before each round so we can compute Δ_i
        self._global_np: Optional[dict[str, np.ndarray]] = None
        # connect to qdrant vector db
        self.qdrant = QdrantClient(url=qdrant_url)
        self._VectorParams = VectorParams
        self._Distance = Distance
        # keeps track of embedding dimension cur used by Qdrant
        self._dim: Optional[int] = None

        self.eval_history = []
        self.detection_history=[]
        self.train_loss_history = []

        # Temporal disagreement tracking
        self.client_status_history = {}
        self.temporal_scores = {}
        self.confirmed_poison = set()

        # Initial monitoring period: rounds 6-10
        self.monitor_rounds = 15

        # First decision: round 11 (if 5)
        self.first_decision_round = (
            self.bootstrap_rounds + self.monitor_rounds + 1
        )

        # Second monitoring period starts at round 12
        self.second_monitor_start = self.first_decision_round + 1

        # Minimum number of monitored rounds before a decision
        self.min_monitor_rounds = 15

    # Capture global weights BEFORE the round starts (needed for Δ_i)
    def configure_train(
    self,
    server_round: int,
    arrays: ArrayRecord,
    train_config: ConfigRecord,
    grid: Grid,
    ):  # convert arrays to dict to inspect model weights -> numpy
        state_dict = arrays.to_torch_state_dict()
        #creates dictionary where keys are paramter names,values are numpy versions
        #                removes gradient tracking, tensor is on cpu,
        self._global_np = {
            k: v.detach().cpu().numpy() 
            for k, v in state_dict.items()
        }

        round_config = ConfigRecord({
            **dict(train_config),
            "server_round": server_round,
            "attack_active": server_round > self.bootstrap_rounds,})

        return super().configure_train(
            server_round, 
            arrays, 
            round_config, 
            grid
        )

    # makes sure qdrant collection exists
    def _ensure_collection(self, dim: int) -> None:
        if self._dim == dim:
            return

    # Create only if missing, don't wipe history mid-run
        if not self.qdrant.collection_exists(self.collection):
            self.qdrant.create_collection(
            collection_name=self.collection,
            vectors_config=self._VectorParams(size=dim, distance=self._Distance.EUCLID),
        )
        self._dim = dim
    # basically where defense logic happens. inspect,score,drop,aggregate
    def aggregate_train(
        self,
        server_round: int,
        replies: Iterable[Message],
    ) -> Tuple[Optional[ArrayRecord], Optional[MetricRecord]]:
        # converts replies to list
        replies_list = list(replies)
        if not replies_list:
            return (None, None)
        # retrieves saved global model and paramter names
        global_np = self._global_np
        keys = list(global_np.keys())
        ################hardcoded for assumption, just for expirements, might have to get rid for real clients#############
        POISON_IDS = {4}
        # Collect client updates Δ_i
        client_ids: List[int] = [] # which client each vector belongs to
        vectors: List[np.ndarray] = [] # embedded feature vectors for each client
        reply_by_index: List[Message] = [] #original reply messages in order

        for msg in replies_list:
            # reads metrics record and converts to normal Python dict, easier to access client_id & train_loss
            met = dict(msg.content["metrics"])
            # gets client id from metric, needed for tracking which client is which,blocking,reporting dropped clients
            cid = int(met["client_id"])

            epochs_completed = int(met["epochs_completed"])

            for epoch_num in range(1, epochs_completed + 1):
                epoch_loss = float(met[f"epoch_{epoch_num}_loss"])

                self.train_loss_history.append(
                    (
                    server_round,
                    cid,
                    epoch_num,
                    epoch_loss,
                )
            )
            # reads returned weights and converts them to pytorch state
            client_sd = msg.content["arrays"].to_torch_state_dict()
            # turns model tensors into numpy arrays
            client_np = {k: v.detach().cpu().numpy() for k, v in client_sd.items()}

            # extracts and converts clients training loss
            train_loss = float(met["train_loss"])
            # computes update for each param
            delta_arrays = [client_np[k] - global_np[k] for k in keys]
            # converts to compact featire vector
            v = embed_update(delta_arrays, train_loss=train_loss)

            # save client info
            client_ids.append(cid)
            vectors.append(v)
            reply_by_index.append(msg)

        #returns client mebedding vectors into 2D matrix
        V = np.stack(vectors, axis=0).astype(np.float32)
        # Normalize embeddings (important for non-IID FL)
        V = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-12)# 1e12 prevents divison by 0

        # Initialize FAISS index 
        if self.faiss_index is None:
            self.faiss_index = faiss.IndexFlatL2(V.shape[1])

        #Insert into Qdrant with payload {round, client_id}
        self._ensure_collection(dim=V.shape[1])

        points = []
        for i, cid in enumerate(client_ids):
            # creates numeric poind id, combines round number & client ID
            pid = int(server_round) * 100000 + int(cid)
            # store  normalized embedding, with round & client metadata as a Qdrant point
            points.append(
                PointStruct(
                    id=pid,
                    vector=V[i].tolist(),
                    payload={"round": int(server_round), "client_id": int(cid),"poisoned": int(cid in POISON_IDS)},
                )
            )
        # inserts points inot Qdrant or updates if they already there
        self.qdrant.upsert(collection_name=self.collection, points=points)

        for vec in V:
            self.faiss_vectors.append(vec)

        # creates array of zeroes to hold anomaly scores for each client
        scores = np.zeros(len(client_ids), dtype=np.float32)
        
        # Score each client using top-K similarity to HISTORY
        # score_i = mean distance to top-K neighbors from earlier rounds
        scores = np.zeros(len(client_ids), dtype=np.float32)

        qdrant_scores = []
        faiss_scores = []
        chroma_scores = []

        # compute anomoly score for each client
        for i in range(len(client_ids)):

            # FAISS SCORING
            if self.faiss_index.ntotal > 0:

                k = min(self.top_k, self.faiss_index.ntotal)

                query_vec = V[i].reshape(1, -1).astype(np.float32)

                distances, indices = self.faiss_index.search(query_vec, k)

                faiss_score = float(np.mean(distances[0]))
                
            else:
                faiss_score = 0.0
            # CHROMA 
            
            if self.chroma_collection.count() > 1:
                chroma_results = self.chroma_collection.query(
                    query_embeddings=[V[i].tolist()],
                    n_results=min(
                        self.top_k,
                        self.chroma_collection.count()
                    ),
                )

                chroma_distances = chroma_results["distances"][0]
                chroma_score = float(
                    np.mean(
                        np.sqrt(
                            np.maximum(chroma_distances, 0.0)
                    )
                )
            )
                
            else:
                chroma_score = 0.0          

            # bootstrap: when there isn’t enough history yet, use within-round median distance
            # important because if early traning then there isnt enough vectos to compare against
            if server_round <= self.bootstrap_rounds:
                # fallback: distance to within-round median center
                c_t = np.median(V, axis=0)
                d = V[i] - c_t
                scores[i] = float(np.sqrt(np.dot(d, d)))
                continue
            # only search earlier rounds (prevents “self-match” and keeps it historical)
            flt = Filter(
                must=[
                    FieldCondition(key="round", range=Range(lt=int(server_round)))
                ]
            )

            hits = self.qdrant.query_points(
            collection_name=self.collection,
            query=V[i].tolist(), # current client embedding
            limit=self.top_k, # number of neighbors
            query_filter=flt, # only earler rounds
            ).points

            # Qdrant returns a distance-like score for Euclidean setups, take mean as anomaly score
            # if qdrant returns no historical neighbors, fall back to within round median
            if len(hits) == 0:
                c_t = np.median(V, axis=0)
                d = V[i] - c_t
                qdrant_score = float(np.sqrt(np.dot(d, d)))
            # if neighbors exist compute mean of returned scors
            else:
                #scores[i] = float(np.mean([h.score for h in hits]))
                qdrant_score = float(np.mean([h.score for h in hits]))

            qdrant_scores.append(qdrant_score)
            faiss_scores.append(faiss_score)
            chroma_scores.append(chroma_score)                

            #combined_score = (qdrant_score + faiss_score + chroma_score ) / 3 
            #scores[i] = combined_score
            #print(
                    #f"Client {client_ids[i]} | "
                    #f"Qdrant={qdrant_score:.4f} | "
                    #f"FAISS={faiss_score:.4f} | "
                    #f"CHROMA={chroma_score:.4f}|"
                    #f"Combined={combined_score:.4f}"
                #)
            #scores[i] = combined_score
        
        self.faiss_index.add(V.astype(np.float32))

        self.chroma_collection.add(
            ids=[
                f"r{server_round}_c{cid}"
                for cid in client_ids
            ],
            embeddings=V.tolist(),
            metadatas=[
                {
                "round": int(server_round),
                "client_id": int(cid),
                }
                for cid in client_ids
            ],
        )
        if server_round <= self.bootstrap_rounds:
            print(f"[Round {server_round}] Baseline phase: no dropping (poison blocked)")
            return super().aggregate_train(server_round, reply_by_index)
        # Normalize scores only after bootstrap
        def normalized_ranks(values):
            values = np.asarray(values, dtype=np.float64)
            size = len(values)

            if size <= 1:
                return np.zeros(size, dtype=np.float64)

            lower = np.sum(
                values[:, None] > values[None, :],
                axis=1
            )

            equal = np.sum(
                values[:, None] == values[None, :],
                axis=1
            )

            return (
                lower + (equal - 1) / 2.0
            ) / (size - 1)


        q_rank = normalized_ranks(qdrant_scores)
        f_rank = normalized_ranks(faiss_scores)
        c_rank = normalized_ranks(chroma_scores)

        # Treat Qdrant and FAISS as one correlated group
        distance_rank = (q_rank + f_rank) / 2.0

        # Combine the distance group with Chroma
        scores = (
            0.5 * distance_rank
            + 0.5 * c_rank
        ).astype(np.float32)

        for i, cid in enumerate(client_ids):
            print(
                f"Client {cid} | "
                f"Qdrant={qdrant_scores[i]:.4f} | "
                f"FAISS={faiss_scores[i]:.4f} | "
                f"Chroma={chroma_scores[i]:.4f} | "
                f"CombinedRank={scores[i]:.3f}"
            )
        #  Drop top p% farthest updates
        n = len(scores) # stores scored clients

        ################ SOFT DECISON ##############
        
        k_drop = int(np.ceil(self.drop_fraction * n)) # computes how many clients to drop
        k_drop = max(0, min(k_drop, n - 1))  # never drop all, aggregation will fail
        #sorts clients indices by score high to lowest. then top k drop
        soft_drop_idx = np.argsort(scores, kind="stable")[::-1][:k_drop]
        # for only SD
        drop_idx = soft_drop_idx
        
        ############### HARD DECISION THRESHOLD ##############
        #mean_score = float(np.mean(scores))
        #std_score = float(np.std(scores))

        #threshold = mean_score + 0.2 * std_score 

        #drop_idx = np.where(scores > threshold)[0] 
        #print(
            #f"[Round {server_round}] "
            #f"mean={mean_score:.4f} "
            #f"std={std_score:.4f} "
            #f"threshold={threshold:.4f}"
        #)

        ################ DISAGREEMENT SCORE ##############
        '''
        qdrant_threshold = float(np.mean(qdrant_scores) + np.std(qdrant_scores))
        faiss_threshold = float(np.mean(faiss_scores) + np.std(faiss_scores))
        chroma_threshold = float(np.mean(chroma_scores) + np.std(chroma_scores))
        #drop_idx = []
        disagreement_scores = []
        round_status = {}

        for i in range(len(client_ids)):

            qdrant_vote = int(
                qdrant_scores[i] > qdrant_threshold
            )

            faiss_vote = int(
                faiss_scores[i] > faiss_threshold
            )

            chroma_vote = int(
                chroma_scores[i] > chroma_threshold
            )

            votes = [
                qdrant_vote,
                faiss_vote,
                chroma_vote
            ]

            poison_votes = sum(votes)

            disagreement_score = (
                min(poison_votes, 3 - poison_votes) / 3.0
            )

            disagreement_scores.append(disagreement_score)

            # Original soft-decision selection
            soft_suspect = i in soft_drop_idx

            # Qdrant and FAISS are correlated L2-based signals
            distance_vote = int(
                qdrant_vote and faiss_vote
            )

            # Combine Euclidean evidence with Chroma
            independent_votes = distance_vote + chroma_vote

            # Strong evidence, or agreement with soft decision
            if (
                independent_votes == 2
                or (soft_suspect and independent_votes >= 1)
            ):
                decision = "Poison"
                status = "P"

            # Some evidence but not enough for Poison
            elif soft_suspect or any(votes):
                decision = "Monitor"
                status = "M"

            else:
                decision = "Keep"
                status = "C"

            round_status[client_ids[i]] = status

            print(
                f"Client {client_ids[i]} | "
                f"soft_suspect={soft_suspect} | "
                f"votes={votes} | "
                f"poison_votes={poison_votes} | "
                f"independent_votes={independent_votes} | "
                f"disagreement={disagreement_score:.4f} | "
                f"decision={decision}"
            )
            # only for normal DS if used
            #if poison_votes >= 2:
               #decision = "Drop"
               #drop_idx.append(i)
            #elif disagreement_score > 0:
                #decision = "Monitor"
            #else:
                #decision = "Keep"
            
         ################ TEMPORAL MONITORING ##############
        
        monitor_start = self.bootstrap_rounds + 1
        monitor_end = self.bootstrap_rounds + self.monitor_rounds

        # PHASE 1: Initial monitoring (Rounds 6-10)
        if monitor_start <= server_round <= monitor_end:

            for cid in client_ids:
                self.client_status_history.setdefault(cid, []).append(
                    round_status[cid]
                )

            print(
                f"[Round {server_round}] "
                f"Initial temporal monitoring: {self.client_status_history}"
            )

            print(
                f"[Round {server_round}] Monitoring only - no dropping"
            )

            return super().aggregate_train(
                server_round, reply_by_index
            )

        # PHASE 2: Start a new expanding window at Round 12
        if server_round == self.second_monitor_start:

            self.client_status_history = {}
            self.temporal_scores = {}
            self.confirmed_poison = set()

            print(
                f"[Round {server_round}] "
                "Starting new expanding monitoring window"
            )

        # Decide using only PREVIOUS rounds
        decision_round = (
            server_round == self.first_decision_round
            or server_round >= (
                self.second_monitor_start + self.min_monitor_rounds
            )
        )

        # Recalculate confirmed clients for this decision only
        self.confirmed_poison = set()

        if decision_round:

            status_weights = {
                "P": 1.0,
                "M": 0.5,
                "C": 0.0,
            }

            print(
                f"[Round {server_round}] Temporal decision "
                "using previous monitoring history"
            )

            for cid in client_ids:

                history = self.client_status_history.get(cid, [])#[-self.monitor_rounds:]

                if len(history) < self.min_monitor_rounds:
                    print(
                        f"Client {cid} | "
                        "Not enough monitoring history"
                    )
                    continue

                temporal_score = sum(
                    status_weights[status]
                    for status in history
                ) / len(history)

                poison_rounds = history.count("P")
                total_rounds = len(history)

                self.temporal_scores[cid] = temporal_score

                # Majority poison votes + weighted temporal threshold
                if (
                    poison_rounds >= 1
                    and temporal_score >= 0.20
                ):
                    self.confirmed_poison.add(cid)

                print(
                    f"[Temporal Decision] "
                    f"Client {cid} | "
                    f"history={history} | "
                    f"poison_rounds={poison_rounds}/{total_rounds} | "
                    f"weight={temporal_score:.3f} | "
                    f"confirmed={cid in self.confirmed_poison}"
                )

        # PHASE 3: Keep expanding the window from Round 12 onward
        if server_round >= self.second_monitor_start:

            # Record this round AFTER making its decision.
            # Round 17 uses 12-16, Round 18 uses 12-17, etc.
            for cid in client_ids:
                self.client_status_history.setdefault(cid, []).append(
                    round_status[cid]
                )

            print(
                f"[Round {server_round}] "
                f"Expanding temporal history: "
                f"{self.client_status_history}"
            )

            # Rounds 12-16 are monitoring only
            if not decision_round:

                print(
                    f"[Round {server_round}] "
                    "Monitoring only - no clients dropped"
                )

                return super().aggregate_train(
                    server_round, reply_by_index
                )

        drop_idx = np.array(
            [
                i 
                for i, cid in enumerate(client_ids)
                if cid in self.confirmed_poison
            ],
            dtype=int
        )
        
    '''

        
        # starts by keeping all clients
        keep_mask = np.ones(n, dtype=bool)
        # then marks dropped as flase
        keep_mask[drop_idx] = False
        
        # builds list from clients that survived filtering
        survivors = [reply_by_index[i] for i in range(n) if keep_mask[i]]
        # builds list of dropped clients
        dropped_clients = [client_ids[i] for i in drop_idx]
        #client2_detected = 2 in dropped_clients #only use for 2 clients
        client4_detected = 4 in dropped_clients
        # prints summrary of round
        poison_dropped = [cid for cid in dropped_clients if cid in POISON_IDS]

        print(
            f"[Round {server_round}] "
            f"scores={dict(zip(client_ids, scores.tolist()))} "
            f"dropped={dropped_clients} "
            f"poison_hit={poison_dropped}" # only use when one poisoned client
            #f"client2_detected={client2_detected} "
            #f"client4_detected={client4_detected}"
        )
        self.detection_history.append((server_round, int(client4_detected))) # only for 1 client
        num_detected = sum(1 for cid in POISON_IDS if cid in dropped_clients)
        #detection_rate = num_detected / len(POISON_IDS) # only for 2 clients
        #self.detection_history.append((server_round, int(client2_detected) + int(client4_detected))) # only for 2 clients

        # only average trusted updates instead of all
        return super().aggregate_train(server_round, survivors)
    # overrides base evaluation aggregation, to record results in eval_history
    def aggregate_evaluate(
        self,
        server_round: int,
        replies: Iterable[Message],
    ) -> Optional[MetricRecord]:

        # ServerApp Strategy API returns a MetricRecord directly, normal FedAvg strat
        agg_metrics = super().aggregate_evaluate(server_round, replies)

        # make sure aggregation succeeds before trying to read metrics
        if agg_metrics is not None:
            m = dict(agg_metrics) # converts to dict
            eval_loss = m.get("eval_loss")
            eval_acc = m.get("eval_acc")
            # stores round #,eval loss,eval acc
            if eval_loss is not None and eval_acc is not None:
                self.eval_history.append(
                    (server_round, float(eval_loss), float(eval_acc))
                )
        return agg_metrics
        