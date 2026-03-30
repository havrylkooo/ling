import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import tensorflow_datasets as tfds
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('TkAgg')  
import string

dataset_name = "emnist/byclass"
dataset, info = tfds.load(dataset_name, with_info=True, as_supervised=True)

full_train_data = dataset['train'].take(80000)


raw_test_samples = list(dataset['test'].take(20))

test_data = dataset['test'].take(15000)
val_size = 10000
val_data = full_train_data.take(val_size)
train_data = full_train_data.skip(val_size)


def normalize_img(image, label):
    image = tf.cast(image, tf.float32) / 255.0
    image = tf.transpose(image, perm=[1, 0, 2])
    return image, label

train_data = train_data.map(normalize_img).batch(32).shuffle(10000)
val_data = val_data.map(normalize_img).batch(32)
test_data = test_data.map(normalize_img).batch(32)

num_classes = info.features['label'].num_classes
model = keras.Sequential([
    layers.Flatten(input_shape=(28, 28, 1)),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

print("Починаємо навчання...")
history = model.fit(train_data, epochs=10, validation_data=val_data)

print("\nОцінка на незалежній тестовій вибірці:")
test_loss, test_acc = model.evaluate(test_data, verbose=2)
print(f'Тестова точність: {test_acc * 100:.2f}%\n')


def get_char(label):
    if label < 10:
        return str(label)
    elif label < 36:
        return string.ascii_uppercase[label - 10]
    else:
        return string.ascii_lowercase[label - 36]


random_images = []
random_labels = []

for image, label in raw_test_samples:
    image_norm = tf.cast(image, tf.float32) / 255.0
    image_norm = tf.transpose(image_norm, perm=[1, 0, 2])
    random_images.append(image_norm.numpy())
    random_labels.append(label.numpy())



fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
epochs_range = range(1, len(history.history['accuracy']) + 1)

ax1.plot(epochs_range, history.history['accuracy'], 'b-o', label='Навчання')
ax1.plot(epochs_range, history.history['val_accuracy'], 'r-o', label='Валідація')
ax1.set_title('Точність по епохах')
ax1.set_xlabel('Епоха')
ax1.set_ylabel('Точність')
ax1.legend()
ax1.grid(True)

ax2.plot(epochs_range, history.history['loss'], 'b-o', label='Навчання')
ax2.plot(epochs_range, history.history['val_loss'], 'r-o', label='Валідація')
ax2.set_title('Втрати по епохах')
ax2.set_xlabel('Епоха')
ax2.set_ylabel('Втрати')
ax2.legend()
ax2.grid(True)

plt.suptitle(f'Результати навчання (тестова точність: {test_acc * 100:.2f}%)')
plt.tight_layout()
fig1.savefig('training_history.png', dpi=100, bbox_inches='tight')
print(" Графік навчання збережено: training_history.png")



fig2, axes = plt.subplots(4, 5, figsize=(15, 10))
axes = axes.flatten()

for i in range(20):
    image = random_images[i]
    label = random_labels[i]

    pred = model.predict(tf.expand_dims(image, axis=0), verbose=0)
    predicted_label = np.argmax(pred)

    axes[i].imshow(image.squeeze(), cmap='gray')
    color = 'green' if predicted_label == label else 'red'
    axes[i].set_title(f'Прогноз: {get_char(predicted_label)}\n(Реально: {get_char(label)})', color=color)
    axes[i].axis('off')

plt.suptitle('Приклади роботи моделі (зелений = правильно, червоний = помилка)')
plt.tight_layout()
fig2.savefig('predictions.png', dpi=100, bbox_inches='tight')
print(" Графік прогнозів збережено: predictions.png")

plt.show()