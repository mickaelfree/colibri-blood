# Llama Blood

`llama-blood` est une première réimplémentation en Blood d’un sous-ensemble des outils de [llama.cpp](https://github.com/ggml-org/llama.cpp). Son [point d’entrée](llama_main.blood) et son [analyseur d’options](llama.blood) compilent dans un exécutable autonome. Il partage avec Colibri le lecteur GGUF, les tokenizers, le moteur d’inférence, l’échantillonnage et les pilotes facultatifs. Il n’exécute aucun binaire externe et ne dépend ni de libllama ni de libggml.

## Essai sous Linux

Depuis la racine du dépôt, avec Blood 0.0.26 et Clang, utilise `./build-blood.sh llama` pour le CPU. Pour ajouter les deux pilotes, utilise les commandes suivantes.

```sh
./build-blood.sh llama cuda vulkan
cd dist-blood
m=/chemin/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf
./llama-blood -m "$m" --info
./llama-blood -m "$m" --tokenize -p "Once upon a time"
./llama-blood -m "$m" --detokenize '[1,9038,2501,263,931]'
./llama-blood -m "$m" -p "Once upon a time" -n 24 --backend cuda --stats
./llama-blood -m "$m" -cnv --backend vulkan -n 128 --temp 0.7 --top-p 0.9 -s 42
```

Le prompt brut est le comportement par défaut. `-cnv` ouvre un dialogue interactif. Avec `-cnv -p "question"`, le programme répond une fois. Le tokenizer ajoute le BOS quand la configuration GGUF le demande. La détokenisation imprime une chaîne JSON, retire le BOS initial, l’EOS et l’espace de préfixe SentencePiece. Le modèle détermine les identifiants utilisés dans l’exemple.

Le décodage est glouton par défaut. Avec `--temp` positif, le [sampler Blood](sampler.blood) retient les `--top-k` meilleurs logits (40 par défaut, de 1 à 1 024), applique la température puis la coupure de probabilité cumulée `--top-p`. La graine initialise une suite Park-Miller locale. Elle ne garantit pas les mêmes tirages que le générateur de llama.cpp. Les graphes GPU renvoient les logits au sampler Blood uniquement si nécessaire.

## Serveur local

```sh
./llama-blood -m "$m" --server --port 8080 --backend cuda
```

Dans un autre terminal, envoie des requêtes JSON.

```sh
curl -s -H 'Content-Type: application/json' http://127.0.0.1:8080/tokenize \
  -d '{"content":"Once upon a time","add_special":true}'
curl -s -H 'Content-Type: application/json' http://127.0.0.1:8080/detokenize \
  -d '{"tokens":[1,9038,2501,263,931]}'
curl -s -H 'Content-Type: application/json' http://127.0.0.1:8080/completion \
  -d '{"prompt":"Once upon a time","n_predict":24,"temperature":0}'
```

Les deux exécutables proposent également [les routes OpenAI locales](README.md#api-locale). Chaque requête repart d’un contexte vide. Le serveur traite une requête à la fois sur la boucle locale, sans streaming HTTP.

## Couverture et limites

Les deux exécutables partagent les [familles GGUF et formats de poids](README.md#modèles-et-formats). Llama utilise le RoPE par paires adjacentes et l’attention groupée. Les modèles sans normalisation des requêtes et des clés sont pris en charge. La voie accélérée gère les variantes denses compatibles. Le contexte est limité à 4 096 tokens ou au maximum déclaré par le modèle, si celui-ci est inférieur.

Ce portage ne remplace pas l’API C de libllama. Il reste à porter entre autres le placement par couche, les grammaires, les adaptateurs LoRA, le multimodal, les autres familles et la totalité des options de ligne de commande. Les gabarits de chat sont prédéfinis, avec reconnaissance du format TinyLlama. L’option `-ngl` accepte seulement `0` pour le CPU et `99` ou `all` pour CUDA. Pour Vulkan, passe `--backend vulkan`.

## Vérification croisée

Le serveur llama.cpp fourni avec Ollama a tokenisé « Once upon a time » et produit 24 tokens sur CPU à température nulle. Les trois moteurs Blood ont retrouvé les cinq tokens d’entrée avec le BOS et les 24 tokens de continuation sur chacun des modèles ci-dessous. Les tests comparent les identifiants et ne préjugent pas de la qualité générale du modèle.

| Poids | Référence | CPU | CUDA | Vulkan |
| --- | --- | ---: | ---: | ---: |
| [TinyLlama 1.1B Chat v1.0 Q4_K_M](https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/tree/52e7645ba7c309695bec7ac98f4f005b139cf465) | [JSON](tools/refs/tinyllama-1.1b-chat-q4_k_m.json) | 24/24 | 24/24 | 24/24 |
| [Stories15M Q4_0](https://huggingface.co/ggml-org/models/tree/499bc8821c6b12b4e53c5bffcb21ec206f212d81/tinyllamas) | [JSON](tools/refs/stories15m-q4_0.json) | 24/24 | 24/24 | 24/24 |
| [Stories15M Q8_0](https://huggingface.co/ggml-org/models/tree/499bc8821c6b12b4e53c5bffcb21ec206f212d81/tinyllamas) | [JSON](tools/refs/stories15m-q8_0.json) | 24/24 | 24/24 | 24/24 |

Depuis la racine du dépôt, avec `m` défini comme dans l’exemple, les contrôles suivants couvrent les graphes, le repli en cas de budget insuffisant et l’isolation des requêtes HTTP.

```sh
./dist-blood/colibri-blood verify "$m" blood/tools/refs/tinyllama-1.1b-chat-q4_k_m.json
python3 blood/tools/graph_smoke.py ./dist-blood/colibri-blood "$m" tinyllama-1.1b-chat-q4_k_m
python3 blood/tools/server_smoke.py ./dist-blood/llama-blood "$m" --llama --backend cuda
```
