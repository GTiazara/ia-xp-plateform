"""

Un MLP résiduel empile des blocs qui ajoutent leur entrée à leur
sortie. Sur des tables, cela montre les connexions résiduelles sans
quitter le contrat `BaseModel` : `forward` renvoie des logits.

"""

import torch
from torch import nn

from ia_xp_plateform.models.base import BaseModel


class ResidualBlock(nn.Module):
    """Un bloc : deux linéaires, une addition avec l'entrée, puis ReLU.

    `y = ReLU(Linear2(ReLU(Linear1(x))) + x)`. Les deux linéaires gardent
    la largeur `width`, pour que l'addition soit possible.
    """

    def __init__(self, width: int) -> None:
        super().__init__()
        self.linear1 = nn.Linear(width, width)
        self.linear2 = nn.Linear(width, width)
        self.activation = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applique le sous-réseau puis ajoute l'entrée (skip)."""
        transformed = self.linear2(self.activation(self.linear1(x)))
        return self.activation(transformed + x)


class ResidualMLP(BaseModel):
    """MLP à blocs résiduels, profondeur réglable.

    Une couche projette les entrées vers `hidden_features`. Puis
    `hidden_layers` blocs résiduels de cette largeur. Une tête linéaire
    donne `output_features` logits, sans sigmoïde.
    """

    def __init__(
        self,
        input_features: int = 2,
        output_features: int = 1,
        hidden_features: int = 16,
        hidden_layers: int = 1,
    ) -> None:
        """Initialise le MLP résiduel.

        Parameters
        ----------
        input_features : int, optional
            Nombre d'entrées, par défaut 2.
        output_features : int, optional
            Nombre de logits en sortie, par défaut 1.
        hidden_features : int, optional
            Largeur des blocs résiduels, par défaut 16.
        hidden_layers : int, optional
            Nombre de blocs résiduels, par défaut 1.
        """
        super().__init__()
        if input_features < 1:
            raise ValueError(
                f"input_features doit être au moins 1 ({input_features})."
            )
        if hidden_features < 1:
            raise ValueError(
                f"hidden_features doit être au moins 1 ({hidden_features})."
            )
        if hidden_layers < 1:
            raise ValueError(
                f"hidden_layers doit être au moins 1 ({hidden_layers})."
            )
        if output_features < 1:
            raise ValueError(
                f"output_features doit être au moins 1 ({output_features})."
            )

        self.output_features = output_features
        self.hidden_layers = hidden_layers
        self.stem = nn.Sequential(
            nn.Linear(input_features, hidden_features),
            nn.ReLU(),
        )
        self.blocks = nn.ModuleList(
            ResidualBlock(hidden_features) for _ in range(hidden_layers)
        )
        self.head = nn.Linear(hidden_features, output_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Calcule un logit par sortie.

        Parameters
        ----------
        x : torch.Tensor
            Tenseur de forme `(batch, input_features)`.

        Returns
        -------
        torch.Tensor
            Tenseur de forme `(batch, output_features)`, sans sigmoïde.
        """
        hidden = self.stem(x)
        for block in self.blocks:
            hidden = block(hidden)
        return self.head(hidden)
