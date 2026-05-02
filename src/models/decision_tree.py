from sklearn.tree import DecisionTreeClassifier


class DecisionTreeModel:
    def __init__(
        self,
        max_depth=5,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42
    ):
        self.model = DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            class_weight="balanced"
        )

    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)

    def predict(self, X):
        return self.model.predict(X)

    def get_feature_importance(self):
        return self.model.feature_importances_