import pandas as pd

GITHUB_PATH_PREFIX = "Ohtani-y/notebooks/blob/main/"

CHAPTER_TO_NB = {
    "はじめに": "01_introduction",
    "テキスト分類": "02_classification",
    "Transformerの構造": "03_transformer-anatomy",
    "多言語固有表現認識": "04_multilingual-ner",
    "テキスト生成": "05_text-generation",
    "要約": "06_summarization",
    "質問応答": "07_question-answering",
    "本番環境でのTransformer効率化": "08_model-compression",
    "少数ラベル・無ラベル学習": "09_few-to-no-labels",
    "Transformerのゼロからの訓練": "10_transformers-from-scratch",
    "将来の方向性": "11_future-directions",
}


def _find_text_in_file(filename, start_prompt, end_prompt):
    """
    Find the text in `filename` between a line beginning with `start_prompt` and before `end_prompt`, removing empty
    lines.

    Copied from: https://github.com/huggingface/transformers/blob/16f0b7d72c6d4e122957392c342b074aa2c5c519/utils/check_table.py#L30
    """
    with open(filename, "r", encoding="utf-8", newline="\n") as f:
        lines = f.readlines()
    # Find the start prompt.
    start_index = 0
    while not lines[start_index].startswith(start_prompt):
        start_index += 1
    start_index += 1

    end_index = start_index
    while not lines[end_index].startswith(end_prompt):
        end_index += 1
    end_index -= 1

    while len(lines[start_index]) <= 1:
        start_index += 1
    while len(lines[end_index]) <= 1:
        end_index -= 1
    end_index += 1
    return "".join(lines[start_index:end_index]), start_index, end_index, lines


def create_table():
    # READMEはGoogle Colab専用のため、Colab列のみを生成します
    data = {"章": [], "Colab": []}
    for title, nb in CHAPTER_TO_NB.items():
        nb_path = f"{GITHUB_PATH_PREFIX}{nb}.ipynb"
        data["章"].append(title)
        data["Colab"].append(
            f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/{nb_path})"
        )
    return pd.DataFrame(data).to_markdown(index=False) + "\n"


def main():
    table = create_table()
    _, start_index, end_index, lines = _find_text_in_file(
        filename="README.md",
        start_prompt="<!--This table is automatically generated, do not fill manually!-->",
        end_prompt="<!--End of table-->",
    )

    with open("README.md", "w", encoding="utf-8", newline="\n") as f:
        f.writelines(lines[:start_index] + [table] + lines[end_index:])


if __name__ == "__main__":
    main()
