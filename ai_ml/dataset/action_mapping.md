# WorldForge Action Mapping

## 1. Introduction
This document describes the action values stored in the WorldForge AI/ML dataset.

## 2. Action Data Format
Actions are stored as NumPy integer arrays inside individual NPZ episode files.

- Data type: int64
- Shape: (10,)
- Current action IDs: 0, 1, 2, 3, 4

## 3. Action ID Reference

| Action ID | Meaning |
|---|---|
| 0 | Pending team confirmation |
| 1 | Pending team confirmation |
| 2 | Pending team confirmation |
| 3 | Pending team confirmation |
| 4 | Pending team confirmation |

Note: The action meanings are provisional and must be confirmed by the WorldForge backend team before model training.

## 4. Purpose
Action mapping helps the AI/ML model understand how user inputs correspond to environment changes.

## 5. Future Improvements
- Confirm action meanings with the backend team.
- Standardize action encoding.
- Validate action values.
- Connect action labels with environment transitions.

## 6. Conclusion
A consistent action mapping is important for training an action-conditioned WorldForge environment model.
