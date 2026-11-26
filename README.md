# Pipeline Híbrido de PDI e Deep Learning para Segmentação e Classificação de Lesões Cutâneas

Este repositório contém o notebook desenvolvido no Google Colab para a etapa de **processamento digital de imagens (PDI) e inferência com Deep Learning** voltada à segmentação e classificação binária de lesões dermatoscópicas entre **Melanoma (MEL)** e **Nevo (NV)**.

---

## Visão Geral do Pipeline

O fluxo implementado no notebook combina técnicas clássicas de visão computacional para isolar a região de interesse (lesão) antes de submetê-la a uma rede neural convolucional pré-treinada para classificação:

1. **Carregamento e Filtragem de Dados:**
   * Download do dataset *ISIC 2019 Preprocessed Leakage-Free Split* (`sudarsan007r/isic-2019-preprocessed-leakage-free-split`) via `kagglehub`.
   * Leitura do arquivo `labels.csv` e filtragem exclusiva das classes `MEL` e `NV` (totalizando **17.397 imagens**).

2. **Segmentação via Processamento Digital de Imagens (`segmentar_lesao_pdi`):**
   * **Filtragem de Ruído:** Aplicação de filtro da mediana (`cv2.medianBlur` com kernel `5x5`) para atenuação de pelos e ruídos impulsivos.
   * **Conversão de Espaço de Cor (`converter_canal_alvo`):** Suporte aos espaços **RGB** (canal B), **HSV** (canal S), **LAB** (canal L invertido), **YUV** (canal Y invertido) e **YIQ** (canal Y invertido via transformação matricial), destacando o contraste entre a lesão e a pele saudável.
   * **Limiarização:** Binarização automática utilizando o método de **Otsu** (`cv2.THRESH_OTSU`).
   * **Morfologia Matemática:** Refinamento da máscara binária com elemento estruturante elíptico (`11x11`), aplicando operações de **Abertura** (remoção de pequenos artefatos externos) e **Fechamento** (preenchimento de falhas internas na máscara).
   * **Avaliação de Segmentação (`calcular_metricas_segmentacao`):** Função auxiliar para cálculo dos coeficientes **IoU (Jaccard)** e **Dice Score** frente às máscaras *ground truth*.

3. **Classificação com Deep Learning (`MobileNetV2`):**
   * Carregamento da arquitetura **MobileNetV2** (`torchvision.models.mobilenet_v2`) adaptada para saída binária (2 classes).
   * Importação dos pesos previamente treinados (`mobilenet_lab_com_pdi.pth`) diretamente do Google Drive para inferência imediata.

4. **Inferência Interativa e Diagnóstico Visual (`testar_imagem_real` & `diagnosticar_lesao_visual`):**
   * Upload interativo de imagens diretamente no ambiente do Google Colab (`google.colab.files`).
   * Aplicação da máscara segmentada sobre a imagem original (`cv2.bitwise_and`), redimensionamento para `224x224` e normalização padrão ImageNet.
   * Exibição comparativa lado a lado contendo: **Imagem Original**, **Máscara PDI gerada** e **Imagem Segmentada com a classe predita e grau de confiança (%)**.

---

## Tecnologias e Bibliotecas Utilizadas

* **Linguagem:** Python 3
* **Deep Learning:** PyTorch, Torchvision (`MobileNetV2`)
* **Visão Computacional & PDI:** OpenCV (`cv2`), Pillow (`PIL`)
* **Manipulação de Dados e Métricas:** Pandas, NumPy, Scikit-Learn
* **Visualização e Ambiente:** Matplotlib, Google Colab (`drive`, `files`), KaggleHub

---

## Como Executar no Google Colab

1. Abra o arquivo `.ipynb` no **Google Colab** (recomenda-se habilitar aceleração por GPU, como a T4).
2. Certifique-se de ter o arquivo de pesos treinados (`mobilenet_lab_com_pdi.pth`) salvo no caminho esperado do Google Drive (`/content/drive/MyDrive/ColorSeg_Skin_Resultados/`) ou ajuste a variável `caminho_pesos` na célula correspondente.
3. Execute as células sequencialmente.
4. Na última célula (`testar_imagem_real(modelo_carregado, espaco="LAB")`), selecione uma imagem dermatoscópica local quando solicitado pelo widget de upload para visualizar a segmentação e a predição do modelo.
