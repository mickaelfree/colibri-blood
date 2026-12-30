# Colibri Blood 0.6

Le moteur s’exécute en local. [Blood 0.0.26](https://github.com/anomalyco/blood/releases/tag/v0.0.26) gère les formats de fichiers, la tokenisation, l’attention, le routage, la récurrence, les caches, la génération, le serveur local et le dialogue avec GTK 4. Le binaire fonctionne hors ligne avec des poids locaux. Le CPU utilise les primitives SIMD et un groupe de tâches Blood. Aucun appel au moteur Colibri C, à llama.cpp ou à Python pendant l’inférence.

Le [pilote commun](driver.blood) gère les allocations et les transferts. Les modules [CUDA](cuda.blood) et [Vulkan](vulkan.blood) enregistrent et rejouent les graphes en appelant directement les pilotes système par FFI. Les [kernels et le générateur de code](../blood-gpu/README.md) sont écrits en Blood. La construction génère les intermédiaires CUDA C++ et GLSL pour les compilateurs de la carte. GTK 4 est lié directement par FFI. Les sources du projet initial restent disponibles dans le fork.

[Llama Blood](LLAMA.md) · [Interface graphique](../blood-desktop/README.md) · [Mesures face à llama.cpp et Blood 0.5](KERNEL-BENCHMARKS.md) · [Mesures face à Colibri C en 0.3](BENCHMARKS.md) · [Colibri de référence](https://github.com/JustVugg/colibri/tree/250de8cee0a18a2fb5c4fb6ce5cf5a0d8532b5ca)

## Démarrer sous Linux

Installe Blood 0.0.26 et Clang. La version testée sur Linux x86-64 utilise Clang 22.1.8. `BLOOD_CC` permet de choisir le compilateur. Le premier chargement récupère la dépendance GGUF épinglée dans [package.lock](package.lock).

Depuis la racine du fork sur la branche `blood`, la première commande compile le moteur CPU. Les arguments de la deuxième ajoutent des composants facultatifs.

```sh
./build-blood.sh
./build-blood.sh cuda vulkan desktop llama
./dist-blood/colibri-gui
./dist-blood/colibri-gui /chemin/modele.gguf cuda
cd dist-blood
./colibri-blood info /chemin/modele.gguf
./colibri-blood chat /chemin/modele.gguf --backend cuda --tokens 128 --stats
```

- CUDA nécessite `nvcc`. La cible par défaut est `sm_75`. Pour une autre carte, règle `CUDA_ARCH` lors de la compilation.
- Vulkan nécessite `glslc` pour compiler les shaders, puis le chargeur Vulkan et un pilote de calcul à l’exécution.
- Le bureau nécessite les bibliothèques de développement GTK 4 et GLib. Utilise `./build-blood.sh desktop` pour le bureau avec CPU seul.
- Conserve `colibri-cuda.fatbin` pour CUDA et le dossier `colibri-vulkan/` pour Vulkan à côté du moteur. Les deux exécutables utilisent les mêmes fichiers. Un périphérique demandé indisponible produit une erreur. La valeur par défaut est `cpu`.

## Modèles et formats

| Conteneur et architecture | Vérification effectuée |
| --- | --- |
| Répertoire OLMoE int8 au format fusionné de Colibri | OLMoE-1B-7B-0125-Instruct complet sur CPU, CUDA et Vulkan |
| GGUF `qwen2`, `qwen3`, `qwen35` | Qwen2.5 1,5B Instruct sur les deux GPU, Qwen3 0,6B et Qwen3.5 0,8B Q4_K_M sur les trois moteurs, y compris les couches Gated DeltaNet de Qwen3.5 |
| GGUF `llama` dense | TinyLlama 1.1B Chat Q4_K_M et Stories15M en Q4_0 et Q8_0 sur CPU, CUDA et Vulkan |
| GGUF `gemma3`, `mistral3`, `qwen2` | Gemma 3 4B IT, Ministral 3B Instruct 2512 et Qwen2.5 7B Instruct 1M Q4_K_M en CUDA et Vulkan |
| GGUF `llama`, `olmoe`, `qwen3moe`, `qwen35moe` | Modèles synthétiques répartis sur deux fichiers avec un calcul de référence NumPy. Le test Qwen3.5 MoE couvre l’attention complète et l’expert partagé. La variante Llama couvre le routage de type Mixtral. |

Le lecteur accepte les GGUF v2/v3 little-endian avec un en-tête de 64 Mio maximum par fichier. Pour des poids fractionnés, ouvre le premier fichier `nom-00001-of-0000N.gguf` et garde les autres parties dans le même dossier. Le lecteur accepte jusqu’à 256 fichiers. Les formats de tenseurs reconnus par le calcul sont F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1, Q2_K à Q6_K et Q8_K. Les projections Q4_K, Q5_K et Q6_K sont calculées directement sur les blocs compressés. Les autres sont décompressées par tranches.

`info` inspecte l’index. L’inférence vérifie aussi la géométrie des tenseurs et le tokenizer. Un nom de famille compatible ne garantit pas la prise en charge de chaque variante ou quantification. Les gabarits de chat sont écrits par famille, sans exécution du Jinja du modèle. Pour contrôler exactement l’entrée, utilise `ids` ou `generate`.

Pour les GGUF Qwen, le moteur conserve les octets UTF-8 d’origine. Un « é » précomposé et un « e » suivi d’un accent aigu peuvent donc donner des tokens différents. La métadonnée `tokenizer.ggml.pre` choisit le découpage. Avec `qwen35`, les marques combinantes font partie des suites de lettres. Le [test sur texte brut](tools/qwen_text.py) compare la tokenisation et la génération des deux serveurs sur des exemples multilingues.

Ce portage traite le texte, une séquence à la fois, avec un contexte maximal de 4 096 tokens et un décodage glouton par défaut. Les autres moteurs du dépôt, dont DeepSeek, GLM et les modèles multimodaux, les têtes MTP, le multi-GPU et la gestion du catalogue de téléchargements de l’application d’origine restent à porter.

## Convertir OLMoE depuis Hugging Face

Si tu as déjà le répertoire OLMoE int8 produit par Colibri, utilise-le directement. Pour partir des poids originaux, récupère [OLMoE-1B-7B-0125-Instruct](https://huggingface.co/allenai/OLMoE-1B-7B-0125-Instruct/tree/b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e) avec les trois fichiers Safetensors et les fichiers JSON. Prévois environ 22 Go pendant la conversion. La commande suivante utilise le client Hugging Face pour le téléchargement initial.

```sh
hf download allenai/OLMoE-1B-7B-0125-Instruct \
  --revision b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e \
  --local-dir ./olmoe-hf
./colibri-blood convert ./olmoe-hf ./olmoe-int8
./colibri-blood info ./olmoe-int8
```

La destination de `convert` doit être nouvelle. Le convertisseur lit les projections séparées `gate_proj`, `up_proj` et `down_proj`, conserve les poids denses F32, BF16 ou F16 et écrit les experts int8 avec une échelle F32 par ligne. Le fichier `config.json` arrive en dernier pour éviter d’ouvrir un modèle partiellement écrit.

## Discuter

```sh
./colibri-blood ask ./olmoe-int8 "Quelle est la capitale de la France ?" --tokens 32
./colibri-blood chat ./olmoe-int8 --tokens 128 --cache 4 --stats
```

Dans `chat`, chaque ligne déclenche une réponse. `/reset` efface la conversation en conservant le cache des experts. `/quit` arrête le programme. Les commandes `ask` et `chat` suivent le gabarit d’OLMoE-1B-7B-0125-Instruct. Ce modèle est principalement anglophone.

Pour une complétion brute, utilise `generate`. Pour examiner les identifiants avant et après génération, utilise `encode` et `ids`.

```sh
./colibri-blood generate ./olmoe-int8 "The capital of France is" --tokens 12
./colibri-blood encode ./olmoe-int8 "The capital of France is"
./colibri-blood ids ./olmoe-int8 '[510,5347,273,6181,310]' --tokens 12
```

Par défaut, le décodage choisit le token le plus probable. Sur GGUF, ajoute `--temp 0.7 --top-k 40 --top-p 0.9 --seed 42` pour échantillonner. Les commandes texte s’arrêtent sur les tokens spéciaux. `ids` et `verify` produisent un nombre fixe de tokens pour permettre les comparaisons. La fenêtre compte au maximum 4 096 tokens, historique, prompt et génération demandée compris. `encode` renvoie les identifiants sans préfixe automatique. Pour `generate`, le moteur ajoute le BOS si le modèle GGUF le demande.

## API locale

```sh
./colibri-blood serve /chemin/modele.gguf --port 8080 --backend cuda --stats
```

Dans un autre terminal, envoie une requête JSON.

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"colibri-blood","messages":[{"role":"user","content":"Bonjour !"}],"max_tokens":32,"temperature":0}'
```

Le serveur écoute sur `127.0.0.1` et propose `GET /health`, `GET /v1/models`, `POST /v1/completions` et `POST /v1/chat/completions`. Il conserve les poids et réinitialise le contexte à chaque requête. Le client renvoie l’historique des messages texte. Le serveur fournit un sous-ensemble de l’API OpenAI, sans authentification ni TLS, réservé à la boucle locale. Il répond en une fois, avec `stream=false` et `n=1`. Les GGUF acceptent aussi `temperature`, `top_k`, `top_p` et `seed`. Voir les [routes compatibles avec llama.cpp](LLAMA.md). La taille maximale du corps JSON est de 128 Kio. Les requêtes avec `Origin` ou un corps découpé en blocs sont refusées.

Avec les [gabarits texte Qwen pris en charge](LLAMA.md#conversations-qwen), le serveur conserve séparément le message système et les tours de dialogue. Sur Qwen3 et Qwen3.5, ajoute `"chat_template_kwargs":{"enable_thinking":false}` au corps JSON pour demander une réponse directe. Sinon, le modèle peut consacrer les premiers tokens à son raisonnement et renvoyer un champ `content` encore vide. Pour les autres gabarits, le premier message utilisateur inclut les instructions système éventuelles.

## Mémoire et débit

Pour OLMoE int8, les poids des experts et les lignes d’embedding sont lus via des fichiers mappés. Le système gère les pages en RAM. `--cache 4` réserve jusqu’à quatre emplacements par couche pour les échelles et les experts sur GPU, soit environ 385 Mio de poids d’experts sur la carte pour le modèle 0125. Les projections denses et le cache KV sont comptés séparément. Le compteur de cache mesure les emplacements du moteur, sans mesurer les lectures physiques sur disque.

Avec `--backend cuda` ou `--backend vulkan`, le moteur essaie automatiquement de charger les Qwen2, Qwen3, Qwen3.5 et Llama denses dans un graphe résident. [Blood](graph.blood) vérifie les formes, choisit les opérations et fusionne les projections contiguës. Les [kernels](../blood-gpu/README.md) conservent les codes quantifiés Q4_K, Q5_K et Q6_K. Sur les Qwen compatibles, les portes récurrentes Q8_0 restent aussi quantifiées. Les autres encodages pris en charge par le graphe passent en F32. Le cache KV, la convolution et les états de DeltaNet restent sur la carte. Pour le décodage glouton, seuls les identifiants prédits reviennent au processeur.

- `--graph on` exige le graphe. `--graph off` force les projections séparées. `--graph auto` utilise ces projections quand la géométrie, le pilote ou la mémoire empêchent le chargement. `--stats` indique le chemin choisi.
- `--stats` indique `mma` sur CUDA et `cooperative` sur Vulkan si les formes et le matériel permettent les kernels matriciels. Le graphe `general` reste disponible pour les autres configurations compatibles. Remplace les fichiers GPU en même temps que l’exécutable lors de la mise à jour vers 0.6.
- En mode glouton, `--batch 4` recherche des suites déjà vues et des champs stables dans les motifs périodiques. Le modèle vérifie les propositions par groupes de quatre et conserve uniquement le préfixe confirmé. `--batch 1` désactive l’anticipation. Les deux modes traitent le prompt par blocs de 32, 128 ou 512 positions selon la longueur et le modèle. L’échantillonnage utilise un seul token par étape.
- Le graphe Vulkan exige Vulkan 1.1, des sous-groupes de 32 avec opérations arithmétiques et permutation, et des tampons adaptés au modèle. Le chemin matriciel demande Vulkan 1.2 et les [extensions prises en charge](vk_tensor.blood) sur NVIDIA. Pour les longs prompts, une variante optionnelle utilise Vulkan 1.3 et `VK_NV_cooperative_matrix2`. Les essais utilisent une RTX 2080 SUPER. Pour CUDA, utilise un SDK avec prise en charge de CUDA Graphs.
- Pour le graphe, `--gpu-mib 2560` limite les poids après préparation. Il faut aussi de la place pour les activations, les états récurrents, les tampons du pilote et le cache KV. `--ctx-size 1024` réduit ce dernier. Le moteur limite chaque grand tampon à moins de 4 Gio.

Sur le chemin GGUF à projections séparées, `--gpu-mib 2560` fixe le seuil de position dans les fichiers en dessous duquel les matrices denses admissibles restent en VRAM. Les autres poids transitent par tranches. Ce seuil exclut les tampons, le contexte du pilote et les allocations temporaires. Réduis-le si la mémoire vidéo est limitée. Les experts GGUF sont lus à la demande.

`--stats` mesure le temps du prompt jusqu’au premier token puis le débit des tokens suivants. Le démarrage et le chargement initial sont exclus, les transferts déclenchés au premier passage sont inclus. La [comparaison avec Colibri C](BENCHMARKS.md) donne aussi la durée du processus entier.

## Développement

Depuis le dossier `blood/` du dépôt, compile le moteur et lance les tests unitaires.

```sh
blood load .
blood check
blood lint
blood test --release --engine native
blood build colibri.main -o colibri-blood
blood build colibri.llama.main -o llama-blood
python3 tools/gguf_parity.py ./colibri-blood
make -C gpu
GPU_SMOKE_LARGE=1 tools/gpu-smoke.sh
python3 tools/gguf_parity.py ./colibri-blood --devices cpu cuda vulkan
python3 tools/server_smoke.py ./colibri-blood /chemin/modele.gguf
python3 tools/bench_smoke.py ./llama-blood "$Q25" tools/refs/qwen2.5-1.5b-instruct-q4_k_m.json
python3 tools/graph_smoke.py ./colibri-blood "$Q25" qwen2.5-1.5b-instruct-q4_k_m
python3 tools/graph_smoke.py ./colibri-blood "$Q3" qwen3-0.6b-q4_k_m
python3 tools/graph_smoke.py ./colibri-blood "$Q35" qwen3.5-0.8b-q4_k_m
```

Le test GGUF utilise NumPy. Le test GPU vérifie aussi la réutilisation des emplacements et une projection dont les poids dépassent 128 Mio. Les tests GPU nécessitent les pilotes, bibliothèques et outils correspondants.

## Vérifier la parité

Les tests Blood fonctionnent sans modèle. Pour comparer aussi les deux convertisseurs et les deux moteurs, le test facultatif ci-dessous construit un petit modèle déterministe local. Il nécessite Python avec les [dépendances de test de Colibri](../c/tools/oracle-requirements.txt) et un compilateur C avec OpenMP.

```sh
make -C ../c olmoe
python3 tools/parity.py ./colibri-blood
```

Le test compare les octets de chaque tenseur, les huit tokens de référence avec quatre tailles de cache et 93 tokens supplémentaires calculés par le moteur C sur quatre prompts. Il vérifie aussi qu’une mauvaise référence et des entrées invalides font échouer la commande.

Pour tester un autre modèle, utilise une référence qui correspond à ses poids exacts. Un fichier JSON contient `prompt_ids` et `full_ids`, deux tableaux d’entiers. Le second commence par le premier et se poursuit avec la suite attendue.

```sh
./colibri-blood verify ./olmoe-int8 reference.json --cache 4 --stats
```

Le code de sortie vaut 0 si tous les tokens correspondent, 1 si la prédiction diffère et 2 en cas d’erreur de lecture ou d’utilisation.

## Origine et licence

Portage des routines de [olmoe.c](../c/olmoe.c), [tok.h](../c/tok.h), [qwen38_nfc.h](../c/qwen38_nfc.h) et [convert_olmoe_merged.py](../c/tools/convert_olmoe_merged.py). Le code de Colibri est distribué sous [licence Apache 2.0](../LICENSE). Voir [NOTICE](../NOTICE) et les [mentions tierces](../THIRD_PARTY_NOTICES.md).

Les tables Unicode de Colibri ont été réorganisées pour Blood avec `python3 tools/unicode_tables.py`. Voir la [licence Unicode](UNICODE-LICENSE.txt). Les outils Python de ce dossier servent à la vérification et à la régénération des tables. Le dépôt ne contient aucun poids.
