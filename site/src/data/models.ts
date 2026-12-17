export interface ModelInfo {
  id: string;
  name: string;
  color: string;
  blurb: string;
}

export const MODEL_INFO: Record<string, ModelInfo> = {
  mlp: {
    id: "mlp",
    name: "MLP",
    color: "#fbbf24",
    blurb:
      "A standard tanh network, 3 layers of 128 units. It learns the training interval, then its output drifts and saturates.",
  },
  siren: {
    id: "siren",
    name: "SIREN",
    color: "#a78bfa",
    blurb:
      "Sine-activated layers. Training error is almost exactly zero, yet outside the training range it does no better than a constant.",
  },
  snake: {
    id: "snake",
    name: "Snake",
    color: "#fb7185",
    blurb:
      "An MLP with the x + sin²(x) activation. Much less wrong than tanh, but still not better than a constant on average.",
  },
  constant: {
    id: "constant",
    name: "Constant",
    color: "#94a3b8",
    blurb:
      "Predicts one learned value. Its error is 1.0 by definition, the bar any model has to clear before low error means anything.",
  },
  search: {
    id: "search",
    name: "Global search",
    color: "#22d3ee",
    blurb:
      "Not a network: an explicit sinusoid whose frequency is found by an exact least-squares scan. It needs no initial frequency.",
  },
  oracle_harmonic: {
    id: "oracle_harmonic",
    name: "Oracle harmonic",
    color: "#67e8f9",
    blurb: "A sinusoid that is handed the true frequency. The upper bound for this setup.",
  },
  learned_harmonic: {
    id: "learned_harmonic",
    name: "Learned harmonic",
    color: "#2dd4bf",
    blurb: "A sinusoid whose frequency is trained by gradient descent from 0.8.",
  },
};
