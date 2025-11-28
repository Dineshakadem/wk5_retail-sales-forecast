import matplotlib.pyplot as plt
import seaborn as sns
import os

def perform_eda(df, figures_path='.'):
    # Example: sales over time
    plt.figure(figsize=(10, 5))
    sns.lineplot(x='DateTime', y='venda', data=df)
    plt.title('Sales over time')
    plt.xlabel('Date')
    plt.ylabel('Sales')
    plt.tight_layout()
    plt.savefig(os.path.join(figures_path, 'sales_over_time.png'))
    plt.show()

    # Histogram of sales
    plt.figure(figsize=(8, 4))
    sns.histplot(df['venda'], bins=30, kde=True)
    plt.title('Sales Distribution')
    plt.xlabel('Sales')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(os.path.join(figures_path, 'sales_distribution.png'))
    plt.show()

    print("EDA plots saved in", figures_path)
