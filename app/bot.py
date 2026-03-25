from aiogram import Bot, Dispatcher, Router


def create_bot(token: str) -> Bot:
    return Bot(token=token)


def create_dispatcher(router: Router) -> Dispatcher:
    dispatcher = Dispatcher()
    dispatcher.include_router(router)
    return dispatcher
