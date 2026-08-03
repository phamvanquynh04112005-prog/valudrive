from django.contrib.auth.hashers import make_password
from django.db import migrations


ADMIN_USERNAME = 'admin'
ADMIN_PASSWORD = 'admin'


def create_demo_admin(apps, schema_editor):
    user_model = apps.get_model('auth', 'User')
    admin_user, _ = user_model.objects.get_or_create(
        username=ADMIN_USERNAME,
        defaults={
            'email': 'admin@valudrive.local',
            'is_staff': True,
            'is_superuser': True,
            'is_active': True,
        },
    )
    admin_user.email = admin_user.email or 'admin@valudrive.local'
    admin_user.is_staff = True
    admin_user.is_superuser = True
    admin_user.is_active = True
    admin_user.password = make_password(ADMIN_PASSWORD)
    admin_user.save(
        update_fields=[
            'email',
            'is_staff',
            'is_superuser',
            'is_active',
            'password',
        ]
    )


def keep_demo_admin(apps, schema_editor):
    # Do not delete a possibly pre-existing account when reversing migrations.
    pass


class Migration(migrations.Migration):
    dependencies = [
        ('predictor', '0004_giathitruong_tindangxe_danhgiaxe_and_more'),
    ]

    operations = [
        migrations.RunPython(create_demo_admin, keep_demo_admin),
    ]
