import matplotlib.pyplot as plt
import seaborn as sns


def plot_class_distribution(df, target_col="Class"):
    fig, ax = plt.subplots(figsize=(7, 4))
    counts = df[target_col].value_counts()
    sns.barplot(x=counts.index, y=counts.values, palette="Blues_d", ax=ax)
    ax.set_title("Distribusi Jumlah Data per Varietas Kacang Kering")
    ax.set_xlabel("Varietas (Class)")
    ax.set_ylabel("Jumlah Data")
    plt.xticks(rotation=30)
    plt.tight_layout()
    return fig


def plot_prediction_proba(prob_dict: dict):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    classes = list(prob_dict.keys())
    values = [v * 100 for v in prob_dict.values()]
    sns.barplot(x=values, y=classes, palette="crest", ax=ax)
    ax.set_title("Probabilitas Prediksi (%)")
    ax.set_xlabel("Probabilitas (%)")
    ax.set_xlim(0, 100)
    plt.tight_layout()
    return fig