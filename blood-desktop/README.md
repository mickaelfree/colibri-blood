# Colibri Blood pour Linux

Cette interface de discussion en français utilise GTK 4 directement depuis Blood. Elle démarre le moteur local Colibri Blood au premier envoi. Elle fonctionne sous X11 et Wayland, sans navigateur ni serveur HTTP.

## Démarrer

Depuis le répertoire contenant les deux exécutables, ouvrez le modèle fourni avec la commande suivante.

```sh
./colibri-blood-desktop-linux-x86_64 \
  ./OLMoE-1B-7B-0125-Instruct-int8 \
  ./colibri-blood-linux-x86_64 cpu
```

Le premier argument désigne un dossier Colibri ou un fichier GGUF pris en charge par le moteur. Utilisez `""` pour ouvrir la fenêtre sans modèle. Le deuxième argument désigne l’exécutable du moteur. Le troisième, facultatif, accepte `cpu`, `cuda` ou `vulkan`. La valeur par défaut est `cpu`. Les accélérateurs nécessitent le pilote système et les programmes du moteur (`colibri-cuda.fatbin` ou le dossier `colibri-vulkan/`).

## Discuter

- **GGUF** et **Dossier** ouvrent le sélecteur de fichiers du système. La compatibilité du modèle est vérifiée par le moteur lors du premier envoi.
- **Entrée** envoie le message. Les retours à la ligne du texte collé sont convertis en espaces. La limite du protocole est de 131 072 octets par message. Le modèle a sa propre limite de contexte.
- **Échap** ou le carré rouge arrête la génération et ferme le processus d’inférence. Le prochain envoi repart avec un contexte vide.
- **Ctrl + N** ou `/reset` ouvre une nouvelle discussion. Changer de modèle ouvre également une nouvelle discussion. Une modification du moteur ou de la longueur prend effet dans une nouvelle discussion au prochain envoi.
- Les réponses arrivent progressivement. L’icône à droite de **Colibri** copie le texte. Les mesures de temps et de débit sont fournies par le moteur.
- Les discussions précédentes sont consultables en lecture seule jusqu’à la fermeture de la fenêtre. L’application ne crée aucun fichier d’historique. Le presse-papiers et les fichiers récents du sélecteur relèvent du système.

## Compiler depuis ce dossier

Prérequis de construction sous Linux x86-64 : Blood 0.0.26, une chaîne de compilation compatible, et les bibliothèques de développement GTK 4 et GLib. Sous Arch Linux, les bibliothèques sont fournies par `gtk4` et ses dépendances. Les tests utilisent `/bin/cat` et peuvent tourner sans écran.

```sh
blood load .
blood check
blood test
blood lint
blood build -o ./colibri-blood-desktop-linux-x86_64
```

Pour isoler la base de travail du compilateur de celle du moteur, définissez `BLOOD_DB` sur un répertoire distinct avant `blood load .`.

## Fonctionnement

`gtk.blood` déclare les liaisons natives, `layout.blood` et `theme.blood` construisent la fenêtre. Le dessin du colibri reprend la grille de pixels de `../assets/colibri-icon.svg`. Le moteur reçoit les arguments `chat MODEL --tokens N --backend DEVICE --stats` sans interpréteur de commandes. Les échanges successifs utilisent le même processus. Les entrées et sorties sont non bloquantes dans `process.blood`. Le marqueur `Generated ` sur la sortie d’erreur délimite une réponse complète, qui peut contenir plusieurs lignes. Le marqueur `Context full` permet d’afficher une erreur et de réviser la question.
