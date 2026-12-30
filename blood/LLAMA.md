# Llama Blood

`llama-blood` est une première réimplémentation en Blood d’un sous-ensemble des outils de [llama.cpp](https://github.com/ggml-org/llama.cpp). Son [point d’entrée](llama_main.blood) et son [analyseur d’options](llama.blood) compilent dans un exécutable autonome. Il partage avec Colibri le lecteur GGUF, les tokenizers, le moteur d’inférence, l’échantillonnage et les pilotes facultatifs. Il n’exécute aucun binaire externe et ne dépend ni de libllama ni de libggml.

La [gestion des tampons](driver.blood), les transferts, la préparation des graphes et leur exécution passent par Blood. Les [kernels de calcul](../blood-gpu/README.md) sont écrits en Blood et traduits en CUDA C++ ou GLSL avant compilation. La version 0.6 ajoute les produits matriciels spécialisés des Qwen denses, l’attention avec cache FP16 et le calcul récurrent de Qwen3.5. Le plan conserve les biais Q, K et V de Qwen2.5 avant la rotation des positions et l’écriture du cache. Les modèles incompatibles avec le graphe passent aux projections séparées en mode automatique.

[Comparaison avec llama.cpp sur trois Qwen en CUDA et Vulkan](KERNEL-BENCHMARKS.md)

## Essai sous Linux

Depuis la racine du dépôt, avec Blood 0.0.26 et Clang, utilise `./build-blood.sh llama` pour le CPU. Pour compiler les programmes des deux GPU, utilise les commandes suivantes.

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

## Mesurer un modèle en Blood

La commande `--bench` exécute une passe de chauffe, puis cinq mesures par défaut. Elle conserve les poids chargés, remet le contexte à zéro entre les passes et compare tous les identifiants à la passe de chauffe. Un changement de sortie interrompt le test. Le mode glouton poursuit la génération pendant exactement `-n` tokens, en écartant les marqueurs de fin. Fournis un texte avec `-p` ou un tableau JSON déjà tokenisé avec `--prompt-ids`. Les identifiants dépendent du modèle.

```sh
./llama-blood -m "$m" --bench -p "Once upon a time" -n 128 -r 6 --backend cuda --graph on
./llama-blood -m "$m" --bench -p "Once upon a time" -n 128 -r 6 --backend vulkan --graph on
```

Chaque ligne JSON indique le moteur, le graphe actif, la taille du lot, les tokens produits et les durées. `prompt_ms` mesure le temps jusqu’au premier token à partir d’une entrée déjà tokenisée. `predicted_per_second` mesure les tokens suivants par seconde. Le chargement, la chauffe et l’impression du JSON sont exclus. Ajoute `--batch 1` pour désactiver l’anticipation et produire un token par étape de décodage. La préparation du prompt conserve les produits matriciels par blocs sur les configurations compatibles.

## Vérifier les tokens

```sh
./llama-blood -m "$m" --verify reference.json --backend cuda --graph on
```

Le fichier contient `prompt_ids` et `full_ids` (entrée suivie de la continuation). Le champ facultatif `ignore_eos` active la suppression des tokens de fin, comme pour les mesures à longueur fixe. La commande exécute le modèle sur les seuls identifiants d’entrée. Elle compare ensuite la continuation à la référence et signale la position du premier écart en partant de 1. Le code de sortie vaut 0 pour une égalité complète, 1 pour une différence ou 2 en cas d’erreur. Le [comparateur](tools/kernel_benchmark.py) écrit des fichiers de référence à partir des réponses du serveur officiel. Le [contrôle des logits](tools/kernel_scores.py) compile séparément deux sondes Blood. Seule la sonde de référence utilise la bibliothèque officielle de llama.cpp. Les deux sondes produisent leur propre suite gloutonne et enregistrent les scores de tout le vocabulaire avant chaque choix. Ce contrôle est exclu des chronométrages.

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

La route `/completion` accepte aussi un tableau d’identifiants dans `prompt` sans ajouter de BOS. `return_tokens: true` renvoie les identifiants de sortie. Le champ `timings` reprend les durées de la commande de mesure. Pour les tests de longueur fixe, `ignore_eos: true` écarte les marqueurs de fin du GGUF avant de choisir le token suivant.

Les deux exécutables proposent également [les routes OpenAI locales](README.md#api-locale). Chaque requête repart d’un contexte vide. Le serveur traite une requête à la fois sur la boucle locale, sans streaming HTTP.

### Conversations Qwen

Avec les GGUF Qwen2.5 Instruct, Qwen3 et Qwen3.5 testés, `POST /apply-template` rend le texte envoyé au modèle par `/v1/chat/completions`. La réponse contient le champ `prompt`. Le serveur lit les marqueurs et le message système par défaut dans les métadonnées du GGUF. Il n’exécute aucun code Jinja. Donne un message système facultatif puis des messages texte alternés, en terminant par `user`. Les appels d’outils, les images et les gabarits personnalisés ne sont pas pris en charge.

```sh
curl -s -H 'Content-Type: application/json' http://127.0.0.1:8080/apply-template \
  -d '{"messages":[{"role":"system","content":"Réponds en français."},{"role":"user","content":"Que vaut 2 + 3 ?"}],"chat_template_kwargs":{"enable_thinking":false}}'
```

- Qwen3 et Qwen3.5 acceptent `chat_template_kwargs.enable_thinking`. Par défaut, la réponse sépare `message.reasoning_content` du texte final `message.content` quand le modèle produit un raisonnement. `"reasoning_format":"none"` conserve les balises dans le texte.
- Avec `/tokenize`, `parse_special` vaut `true` par défaut. La valeur `false` traite les marqueurs de contrôle comme du texte. Sur Qwen, `/detokenize` restitue aussi les marqueurs. Le serveur compte le token de fin parmi les tokens générés sans en afficher le texte.
- Sur Qwen3.5, les points de reprise du calcul récurrent dépendent des tours du dialogue. `/completion` avec les mêmes identifiants peut donc donner une suite différente de la route de chat, y compris dans llama.cpp. Le [test de dialogue](tools/qwen_chat.py) compare chaque route à son équivalent sur le même GPU.
- En dialogue interactif, le programme conserve le cache de la session et ajoute chaque tour à la suite. La route HTTP reconstruit tout l’historique et retire les blocs de raisonnement achevés des tours précédents sur Qwen3 et Qwen3.5.

## Couverture et limites

Les deux exécutables partagent les [familles GGUF et formats de poids](README.md#modèles-et-formats). Llama utilise le RoPE par paires adjacentes et l’attention groupée. Les modèles sans normalisation des requêtes et des clés sont pris en charge. La voie accélérée gère les variantes denses compatibles. Le contexte est limité à 4 096 tokens ou au maximum déclaré par le modèle, si celui-ci est inférieur.

Ce portage ne remplace pas l’API C de libllama. Il reste à porter entre autres le placement par couche, les grammaires, les adaptateurs LoRA, le multimodal, les autres familles et la totalité des options de ligne de commande. Les gabarits de chat sont prédéfinis, avec reconnaissance de TinyLlama et des variantes texte Qwen décrites ci-dessus. L’option `-ngl` accepte seulement `0` pour le CPU et `99` ou `all` pour CUDA. Pour Vulkan, passe `--backend vulkan`.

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
